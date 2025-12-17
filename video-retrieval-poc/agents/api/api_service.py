import os
import sys
import logging
import ffmpeg
from typing import List, Optional, TYPE_CHECKING
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import shutil

if TYPE_CHECKING:
    import torch
    from sentence_transformers import SentenceTransformer
    from qdrant_client import QdrantClient

# Add project root to path
sys.path.append(os.getcwd())

# Setup FFmpeg Path
possible_ffmpeg_paths = [
    Path("tools/ffmpeg/ffmpeg-7.0-full_build/bin"),      # If running from root
    Path("../tools/ffmpeg/ffmpeg-7.0-full_build/bin"),   # If running from video-retrieval-poc
]

tools_ffmpeg_bin = None
for p in possible_ffmpeg_paths:
    if p.exists():
        tools_ffmpeg_bin = p.resolve()
        break

if tools_ffmpeg_bin:
    os.environ["PATH"] = str(tools_ffmpeg_bin) + os.pathsep + os.environ["PATH"]
    print(f"FFmpeg found at: {tools_ffmpeg_bin}")
else:
    print("Warning: FFmpeg not found in tools directory. Ensure it is installed or in PATH.")

from agents.common.config import settings
from agents.common.database import get_db_session
from agents.common.models import Video, Chunk

# Logging
logging.basicConfig(level=settings.LOG_LEVEL, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("api_agent")

# Global State for Models
class GlobalState:
    model: Optional["SentenceTransformer"] = None

state = GlobalState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading Embedding Model...")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state.model = SentenceTransformer(settings.EMBEDDING_MODEL, device=device)
    
    yield
    # Shutdown
    logger.info("Shutting down API...")
    state.model = None

app = FastAPI(title="Video Retrieval API", lifespan=lifespan)

# --- Schemas ---
class SearchResult(BaseModel):
    video_id: str
    filename: str
    text: str
    start_time: float
    end_time: float
    score: float
    clip_url: str

# --- Endpoints ---

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    try:
        # Ensure inbox exists
        settings.VIDEO_INBOX_FOLDER.mkdir(parents=True, exist_ok=True)
        
        file_path = settings.VIDEO_INBOX_FOLDER / file.filename
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        return {"filename": file.filename, "status": "uploaded"}
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Video Retrieval API"}


@app.get("/videos")
def list_videos():
    with get_db_session() as db:
        videos = db.query(Video).filter(Video.status == "ready").all()
        return [
            {
                "id": v.id,
                "filename": v.filename,
                "duration": v.duration_seconds,
                "resolution": v.resolution
            }
            for v in videos
        ]

@app.get("/search", response_model=List[SearchResult])
def search(q: str = Query(..., min_length=2)):
    if not state.model:
        raise HTTPException(status_code=503, detail="Search services not initialized")
        
    # 1. Embed Query
    query_vector = state.model.encode(q).tolist()
    
    # 2. Search Qdrant
    try:
        from qdrant_client import QdrantClient
        
        if settings.QDRANT_URL:
            client = QdrantClient(url=settings.QDRANT_URL)
        else:
            client = QdrantClient(path=settings.QDRANT_PATH)
            
        # Helper to safely search a collection
        def safe_search(collection_name, boost=1.0, type_label="dialogue"):
            try:
                hits = client.search(
                    collection_name=collection_name,
                    query_vector=query_vector,
                    limit=5
                )
                return [{"hit": hit, "score": hit.score * boost, "type": type_label} for hit in hits]
            except Exception:
                return []

        # Search both streams
        results_dialogue = safe_search(settings.QDRANT_DIALOGUE_COLLECTION, boost=1.0, type_label="dialogue")
        results_visual = safe_search(settings.QDRANT_VISUAL_COLLECTION, boost=1.2, type_label="visual")
        
        # Combine and Sort
        all_results = results_dialogue + results_visual
        all_results.sort(key=lambda x: x["score"], reverse=True)
        
        # Deduplicate
        seen = set()
        unique_results = []
        for item in all_results:
            payload = item["hit"].payload
            key = f"{payload.get('video_id')}_{int(payload.get('start_time'))}"
            if key not in seen:
                seen.add(key)
                unique_results.append(item)
                if len(unique_results) >= 5:
                    break
                    
    except Exception as e:
        logger.error(f"Qdrant search error: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
    response = []
    for item in unique_results:
        hit = item["hit"]
        payload = hit.payload
        video_id = payload.get("video_id")
        start = payload.get("start_time")
        end = payload.get("end_time")
        
        clip_url = f"/clip/{video_id}?start={start}&end={end}"
        
        origin_text = payload.get("text", "")
        if item["type"] == "visual" and not origin_text.startswith("[Visual]"):
             display_text = f"👁️ {origin_text}"
        elif item["type"] == "dialogue":
             display_text = f"💬 {origin_text}"
        else:
             display_text = origin_text

        response.append(SearchResult(
            video_id=video_id,
            filename=payload.get("filename"),
            text=display_text,
            start_time=start,
            end_time=end,
            score=item["score"],
            clip_url=clip_url
        ))
        
    return response

@app.get("/clip/{video_id}")
def get_clip(video_id: str, start: float, end: float):
    """
    Dynamically cuts a clip from the source video and returns it.
    """
    with get_db_session() as db:
        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            raise HTTPException(status_code=404, detail="Video not found")
        
        source_path = Path(video.file_path)
        if not source_path.exists():
             raise HTTPException(status_code=404, detail="Source video file missing")

        # Ensure clip output dir exists
        settings.CLIP_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
        
        # Unique clip name
        clip_filename = f"{video_id}_{start:.2f}_{end:.2f}.mp4"
        clip_path = settings.CLIP_OUTPUT_FOLDER / clip_filename
        
        # If cached, return it
        if clip_path.exists():
            return FileResponse(clip_path, media_type="video/mp4", filename=clip_filename)
        
        # Generate Clip using FFmpeg
        try:
            logger.info(f"Generating clip for {video.filename} ({start}-{end})")
            (
                ffmpeg
                .input(str(source_path), ss=start, t=end-start)
                .output(str(clip_path), c="copy") # Stream copy is fast/lossless but requires keyframes.
                # If 'c="copy"' is inaccurate, remove it to re-encode (slower but precise).
                # For POC, we'll try re-encoding for precision if copy fails or is inaccurate?
                # Let's switch to re-encoding (default) for better precision on cuts, 
                # but use 'fast' preset.
                .overwrite_output()
                .run(quiet=True)
            )
            return FileResponse(clip_path, media_type="video/mp4", filename=clip_filename)
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")
            raise HTTPException(status_code=500, detail="Could not generate clip")

# Mount frontend
# Resolve absolute path to frontend relative to this file
frontend_dir = Path(__file__).resolve().parent.parent.parent / "frontend"

if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
else:
    logger.error(f"Frontend directory not found: {frontend_dir}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)
