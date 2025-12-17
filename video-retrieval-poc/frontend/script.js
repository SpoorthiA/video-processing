document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const statusText = document.getElementById('uploadStatus');
    const logContainer = document.getElementById('logContainer');
    const toggleLogsBtn = document.getElementById('toggleLogs');
    const searchInput = document.getElementById('searchInput');
    const sendBtn = document.getElementById('searchBtn');
    const chatHistory = document.getElementById('chatHistory');

    // --- Theme Toggle ---
    const themeToggleBtn = document.getElementById('themeToggle');
    const themeIcon = themeToggleBtn ? themeToggleBtn.querySelector('i') : null;

    function setTheme(theme) {
        document.documentElement.setAttribute('data-theme', theme);
        localStorage.setItem('theme', theme);
        
        if (themeIcon) {
            if (theme === 'light') {
                themeIcon.classList.replace('fa-sun', 'fa-moon');
            } else {
                themeIcon.classList.replace('fa-moon', 'fa-sun');
            }
        }
    }

    // Initialize theme
    const savedTheme = localStorage.getItem('theme') || 'dark';
    setTheme(savedTheme);

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';
            const newTheme = currentTheme === 'light' ? 'dark' : 'light';
            setTheme(newTheme);
        });
    }

    // --- Logging System ---
    function addLog(message) {
        const entry = document.createElement('div');
        entry.className = 'log-entry';
        
        const now = new Date();
        const timeString = now.toLocaleTimeString('en-US', { hour12: false });
        
        entry.innerHTML = `<span class="timestamp">[${timeString}]</span> ${message}`;
        logContainer.appendChild(entry);
        logContainer.scrollTop = logContainer.scrollHeight;
    }

    addLog('System initialized.');
    addLog('Ready for video ingestion.');

    // --- Log Toggle ---
    if (toggleLogsBtn) {
        toggleLogsBtn.addEventListener('click', () => {
            logContainer.classList.toggle('minimized');
            const icon = toggleLogsBtn.querySelector('i');
            if (logContainer.classList.contains('minimized')) {
                icon.classList.replace('fa-chevron-down', 'fa-chevron-up');
            } else {
                icon.classList.replace('fa-chevron-up', 'fa-chevron-down');
            }
        });
    }

    // --- Drag & Drop Upload Handling ---
    if (dropZone) {
        dropZone.addEventListener('click', () => fileInput.click());

        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileUpload(files[0]);
            }
        });
    }

    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileUpload(e.target.files[0]);
            }
        });
    }

    async function handleFileUpload(file) {
        const formData = new FormData();
        formData.append('file', file);

        statusText.textContent = `Uploading ${file.name}...`;
        addLog(`Starting upload: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            if (response.ok) {
                const result = await response.json();
                statusText.textContent = 'Upload complete!';
                statusText.style.color = 'var(--success)';
                addLog(`Upload successful: ${result.filename}`);
                addLog('Video queued for processing (Ingestion Agent notified).');
                
                // Simulate processing logs
                setTimeout(() => addLog(`Extracting audio from ${result.filename}...`), 2000);
                setTimeout(() => addLog(`Transcribing audio...`), 4500);
                setTimeout(() => addLog(`Generating embeddings...`), 8000);
                setTimeout(() => addLog(`Indexing complete. Video ready for search.`), 12000);
            } else {
                const err = await response.text();
                throw new Error(err);
            }
        } catch (error) {
            console.error('Upload error:', error);
            statusText.textContent = 'Upload failed.';
            statusText.style.color = 'var(--error)';
            addLog(`Error uploading file: ${error.message}`);
        } finally {
            fileInput.value = ''; 
        }
    }

    // --- Chat / Search Handling ---
    function appendMessage(sender, content, isHtml = false) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}-message`;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        if (isHtml) {
            contentDiv.innerHTML = content;
        } else {
            contentDiv.textContent = content;
        }
        
        msgDiv.appendChild(contentDiv);
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    async function handleSearch() {
        const query = searchInput.value.trim();
        if (!query) return;

        appendMessage('user', query);
        searchInput.value = '';
        
        const loadingId = 'loading-' + Date.now();
        const loadingDiv = document.createElement('div');
        loadingDiv.className = 'message system-message';
        loadingDiv.id = loadingId;
        loadingDiv.innerHTML = '<div class="message-content">Searching video archives...</div>';
        chatHistory.appendChild(loadingDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;

        addLog(`Processing query: "${query}"`);

        try {
            const response = await fetch(`/search?q=${encodeURIComponent(query)}`);
            const results = await response.json();
            
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) loadingEl.remove();

            if (results.length === 0) {
                appendMessage('system', 'No relevant video clips found.');
                addLog('Search completed. No results.');
                return;
            }

            addLog(`Found ${results.length} matches.`);

            let resultHtml = `Found ${results.length} relevant clips:<br>`;
            
            results.forEach(res => {
                // Determine score badge class
                const scorePct = res.score * 100;
                let badgeClass = 'score-med';
                if (scorePct >= 80) badgeClass = 'score-high';

                // Highlight keywords in text (simple implementation)
                const highlightedText = res.text.replace(new RegExp(query, 'gi'), match => `<span class="highlight">${match}</span>`);

                resultHtml += `
                    <div class="video-result">
                        <div class="video-header">
                            <span class="filename">${res.filename}</span>
                            <span class="score-badge ${badgeClass}">${scorePct.toFixed(0)}% Match</span>
                        </div>
                        <div class="video-body">
                            <div class="transcript-text">"${highlightedText}"</div>
                            <div class="video-player-container">
                                <video controls width="100%" src="${res.clip_url}"></video>
                            </div>
                            <div class="video-footer">
                                ${res.start_time.toFixed(1)}s - ${res.end_time.toFixed(1)}s
                            </div>
                        </div>
                    </div>
                `;
            });

            appendMessage('system', resultHtml, true);

        } catch (error) {
            console.error('Search error:', error);
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) loadingEl.remove();
            
            appendMessage('system', 'Sorry, an error occurred while searching.');
            addLog(`Search error: ${error.message}`);
        }
    }

    if (sendBtn) {
        sendBtn.addEventListener('click', handleSearch);
    }
    
    if (searchInput) {
        searchInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                handleSearch();
            }
        });
    }
});
