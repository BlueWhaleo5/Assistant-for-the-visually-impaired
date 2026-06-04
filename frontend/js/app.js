'use strict';

// Config
const API = { detect: '/api/detect', ocr: '/api/ocr', vqa: '/api/vqa' };
const WS_URL = `ws://${location.host}/ws/detect`;

// Streaming tunables
const STREAM_INTERVAL_MS = 350;   // max one inference per ~350 ms
const MOTION_THRESHOLD = 18;    // mean pixel diff to consider as motion
const MOTION_SAMPLE_STEP = 6;     // sample every N-th pixel (perf)
const SEND_EVERY_N_FRAMES = 1;     // send every frame that passes motion check
const IDLE_SEND_INTERVAL_S = 3;     // also send every 3 s even without motion

// State
let stream = null;
let facingMode = 'environment';
let activeTab = 'obstacle';
let lastAudioB64 = null;

// Streaming state
let ws = null;
let isStreaming = false;
let streamTimer = null;
let prevFrameData = null;
let lastSendTime = 0;
let fpsHistory = [];
let frameSentAt = 0;

// DOM refs
const video = document.getElementById('cameraFeed');
const canvas = document.getElementById('overlayCanvas');
const ctx = canvas.getContext('2d');
const placeholder = document.getElementById('cameraPlaceholder');
const startCameraBtn = document.getElementById('startCameraBtn');
const stopCameraBtn = document.getElementById('stopCameraBtn');
const switchCameraBtn = document.getElementById('switchCameraBtn');
const realtimeBtn = document.getElementById('realtimeBtn');
const realtimeBtnText = document.getElementById('realtimeBtnText');
const cameraStatus = document.getElementById('cameraStatus');
const cameraStatusTxt = document.getElementById('cameraStatusText');
const streamingStatusEl = document.getElementById('streamingStatus');
const streamStatusText = document.getElementById('streamStatusText');
const fpsBadge = document.getElementById('fpsBadge');
const motionBadge = document.getElementById('motionBadge');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const audioSection = document.getElementById('audioSection');
const audioPlayer = document.getElementById('audioPlayer');
const replayBtn = document.getElementById('replayBtn');

const panels = {
    obstacle: document.getElementById('panel-obstacle'),
    ocr: document.getElementById('panel-ocr'),
    vqa: document.getElementById('panel-vqa'),
};
const detectResult = document.getElementById('detectResult');
const ocrResult = document.getElementById('ocrResult');
const vqaResult = document.getElementById('vqaResult');

// Camera
async function startCamera() {
    try {
        if (stream) stopCamera();
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
            audio: false,
        });
        video.srcObject = stream;
        await video.play();

        placeholder.classList.add('hidden');
        video.parentElement.classList.add('camera-active');
        stopCameraBtn.hidden = false;
        switchCameraBtn.hidden = false;
        realtimeBtn.hidden = false;
        setStatus('live', '● Live');
        prevFrameData = null;
    } catch (err) {
        setStatus('error', 'Camera error');
        showError(detectResult, `Camera access denied: ${err.message}`);
    }
}

function stopCamera() {
    stopStreaming();
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    video.srcObject = null;
    placeholder.classList.remove('hidden');
    video.parentElement.classList.remove('camera-active');
    video.parentElement.classList.remove('realtime-active');
    stopCameraBtn.hidden = true;
    switchCameraBtn.hidden = true;
    realtimeBtn.hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setStatus('idle', 'Camera off');
    prevFrameData = null;
}

async function switchCamera() {
    const wasStreaming = isStreaming;
    if (wasStreaming) stopStreaming();
    facingMode = facingMode === 'environment' ? 'user' : 'environment';
    await startCamera();
    if (wasStreaming) startStreaming();
}

function setStatus(type, text) {
    cameraStatus.className = `status-pill status-${type}`;
    cameraStatusTxt.textContent = text;
}

// Capture helpers
function captureFrameBlob(quality = 0.82) {
    if (!stream) return Promise.resolve(null);
    const off = document.createElement('canvas');
    off.width = video.videoWidth || 640;
    off.height = video.videoHeight || 480;
    off.getContext('2d').drawImage(video, 0, 0);
    return new Promise(resolve => off.toBlob(resolve, 'image/jpeg', quality));
}

// Compute mean absolute pixel difference between two ImageData objects.
// Sampled every MOTION_SAMPLE_STEP pixels for performance.
function computeMotionScore(dataA, dataB) {
    if (!dataA || !dataB) return 999;
    const a = dataA.data, b = dataB.data;
    let sum = 0, count = 0;
    for (let i = 0; i < a.length; i += 4 * MOTION_SAMPLE_STEP) {
        sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
        count++;
    }
    return sum / (count * 3);
}

function grabFrameData() {
    if (!stream || video.videoWidth === 0) return null;
    const w = Math.round(video.videoWidth / 4);   // downsample for diff only
    const h = Math.round(video.videoHeight / 4);
    const tmp = document.createElement('canvas');
    tmp.width = w; tmp.height = h;
    tmp.getContext('2d').drawImage(video, 0, 0, w, h);
    return tmp.getContext('2d').getImageData(0, 0, w, h);
}

// WebSocket Streaming
function startStreaming() {
    if (isStreaming) return;
    if (!stream) { alert('Start the camera first.'); return; }

    isStreaming = true;
    realtimeBtn.classList.add('active');
    realtimeBtnText.textContent = 'Stop Scan';
    video.parentElement.classList.add('realtime-active');
    streamingStatusEl.hidden = false;
    streamStatusText.textContent = 'Connecting…';

    ws = new WebSocket(WS_URL);
    ws.binaryType = 'blob';

    ws.onopen = () => {
        streamStatusText.textContent = 'Scanning…';
        scheduleStreamFrame();
    };

    ws.onmessage = (ev) => {
        try {
            const data = JSON.parse(ev.data);
            if (data.heartbeat) return;
            if (data.error) { console.warn('WS error:', data.error); return; }

            // FPS tracking
            const now = performance.now();
            const elapsed = (now - frameSentAt) / 1000;
            if (elapsed > 0) {
                fpsHistory.push(1 / elapsed);
                if (fpsHistory.length > 10) fpsHistory.shift();
                const avgFps = fpsHistory.reduce((a, b) => a + b, 0) / fpsHistory.length;
                fpsBadge.textContent = `${avgFps.toFixed(1)} fps`;
            }

            // Render obstacles
            renderDetection(data);
            drawBoxes(data.objects);

            // Play audio only if provided (means labels changed)
            if (data.audio_b64) {
                playAudio(data.audio_b64);
            }
        } catch (e) {
            console.error('WS parse error:', e);
        }
    };

    ws.onerror = (e) => {
        streamStatusText.textContent = 'Connection error';
        console.error('WebSocket error:', e);
    };

    ws.onclose = () => {
        if (isStreaming) {
            streamStatusText.textContent = 'Reconnecting…';
            setTimeout(() => { if (isStreaming) startStreaming(); }, 2000);
        }
    };
}

function stopStreaming() {
    isStreaming = false;
    clearTimeout(streamTimer);
    if (ws) { ws.close(); ws = null; }
    realtimeBtn.classList.remove('active');
    realtimeBtnText.textContent = 'Live Scan';
    video.parentElement.classList.remove('realtime-active');
    streamingStatusEl.hidden = true;
    motionBadge.hidden = true;
    fpsHistory = [];
    fpsBadge.textContent = '– fps';
}

function toggleStreaming() {
    if (isStreaming) stopStreaming();
    else startStreaming();
}

function scheduleStreamFrame() {
    if (!isStreaming) return;
    streamTimer = setTimeout(sendStreamFrame, STREAM_INTERVAL_MS);
}

async function sendStreamFrame() {
    if (!isStreaming || !ws || ws.readyState !== WebSocket.OPEN) {
        scheduleStreamFrame();
        return;
    }

    const now = Date.now();
    const currentFrameData = grabFrameData();
    const motionScore = computeMotionScore(prevFrameData, currentFrameData);
    const idleTimeout = (now - lastSendTime) > IDLE_SEND_INTERVAL_S * 1000;

    const shouldSend = motionScore > MOTION_THRESHOLD || idleTimeout || !prevFrameData;

    motionBadge.hidden = motionScore <= MOTION_THRESHOLD;

    if (shouldSend) {
        prevFrameData = currentFrameData;
        lastSendTime = now;
        frameSentAt = performance.now();

        try {
            const blob = await captureFrameBlob(0.75);
            if (blob && ws && ws.readyState === WebSocket.OPEN) {
                ws.send(blob);
            }
        } catch (e) {
            console.warn('Frame send error:', e);
        }
    }

    scheduleStreamFrame();
}

// Loading overlay (for manual captures)
function showLoading(msg = 'Analyzing…') {
    loadingText.textContent = msg;
    loadingOverlay.hidden = false;
    setStatus('processing', 'Processing…');
}

function hideLoading() {
    loadingOverlay.hidden = true;
    if (stream) setStatus('live', '● Live');
    else setStatus('idle', 'Camera off');
}

// Audio TTS
function playAudio(b64) {
    if (!b64) return;
    lastAudioB64 = b64;
    audioPlayer.src = `data:audio/mp3;base64,${b64}`;
    audioSection.hidden = false;
    audioPlayer.play().catch(e => console.warn('Audio play blocked:', e));
}

replayBtn.addEventListener('click', () => { if (lastAudioB64) audioPlayer.play(); });

// HTTP API calls (manual capture)

async function doDetect() {
    const blob = await captureFrameBlob();
    if (!blob) { alert('Please start the camera first.'); return; }
    showLoading('Detecting obstacles…');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    detectResult.innerHTML = '';
    try {
        const fd = new FormData();
        fd.append('file', blob, 'frame.jpg');
        const res = await fetch(API.detect, { method: 'POST', body: fd });
        if (!res.ok) throw new Error(`Server error ${res.status}`);
        const data = await res.json();
        renderDetection(data);
        drawBoxes(data.objects);
        playAudio(data.audio_b64);
    } catch (err) {
        showError(detectResult, err.message);
    } finally {
        hideLoading();
    }
}

async function doOCR() {
    const blob = await captureFrameBlob();
    if (!blob) { alert('Please start the camera first.'); return; }
    const lang = document.getElementById('ocrLang').value;
    showLoading('Reading text…');
    ocrResult.innerHTML = '';
    try {
        const fd = new FormData();
        fd.append('file', blob, 'frame.jpg');
        fd.append('lang', lang);
        const res = await fetch(API.ocr, { method: 'POST', body: fd });
        if (!res.ok) throw new Error(`Server error ${res.status}`);
        const data = await res.json();
        renderOCR(data);
        playAudio(data.audio_b64);
    } catch (err) {
        showError(ocrResult, err.message);
    } finally {
        hideLoading();
    }
}

async function doVQA() {
    const blob = await captureFrameBlob();
    if (!blob) { alert('Please start the camera first.'); return; }
    const question = document.getElementById('vqaQuestion').value.trim();
    showLoading(question ? 'Answering…' : 'Describing scene…');
    vqaResult.innerHTML = '';
    try {
        const fd = new FormData();
        fd.append('file', blob, 'frame.jpg');
        fd.append('question', question);
        const res = await fetch(API.vqa, { method: 'POST', body: fd });
        if (!res.ok) throw new Error(`Server error ${res.status}`);
        const data = await res.json();
        renderVQA(data);
        playAudio(data.audio_b64);
    } catch (err) {
        showError(vqaResult, err.message);
    } finally {
        hideLoading();
    }
}

// Render helpers

const WARN_EMOJIS = {
    person: '🚶', car: '🚗', truck: '🚛', bus: '🚌', bicycle: '🚲',
    motorcycle: '🏍️', chair: '🪑', table: '🪑', dog: '🐕', cat: '🐈',
    bottle: '🍾', cup: '☕', laptop: '💻', phone: '📱', book: '📚',
    default: '⚠️',
};

function getEmoji(label) { return WARN_EMOJIS[label.toLowerCase()] || WARN_EMOJIS.default; }

function getWarnClass(distance) {
    if (distance.includes('< 1')) return 'warn-critical';
    if (distance.includes('1–2')) return 'warn-close';
    if (distance.includes('2–4')) return 'warn-moderate';
    return '';
}

function renderDetection(data) {
    detectResult.innerHTML = '';
    if (!data.objects || data.objects.length === 0) {
        detectResult.innerHTML = `<div class="no-result">✅ Path appears clear.</div>`;
        return;
    }
    const listDiv = document.createElement('div');
    listDiv.className = 'obj-list';
    data.objects.slice(0, 8).forEach(obj => {
        const card = document.createElement('div');
        card.className = `obj-card ${getWarnClass(obj.distance)}`;
        card.innerHTML = `
      <span class="obj-emoji">${getEmoji(obj.label)}</span>
      <div class="obj-info">
        <div class="obj-label">${escHtml(obj.label)}</div>
        <div class="obj-distance">📍 ${escHtml(obj.distance)}</div>
      </div>
      <div class="obj-conf">${Math.round(obj.confidence * 100)}%</div>`;
        listDiv.appendChild(card);
    });
    detectResult.appendChild(listDiv);
}

function renderOCR(data) {
    const card = document.createElement('div');
    card.className = 'text-card';
    card.innerHTML = data.text?.trim()
        ? `<h3>Detected Text</h3><p>${escHtml(data.text)}</p>`
        : `<p class="no-result">No readable text found.</p>`;
    ocrResult.appendChild(card);
}

function renderVQA(data) {
    const card = document.createElement('div');
    card.className = 'text-card';
    card.innerHTML = `
    <h3>❓ ${escHtml(data.question || 'Scene Description')}</h3>
    <p class="answer-highlight">${escHtml(data.answer)}</p>`;
    vqaResult.appendChild(card);
}

function showError(container, msg) {
    container.innerHTML = `<div class="no-result" style="color:var(--accent-crit)">⚠️ Error: ${escHtml(msg)}</div>`;
}

function escHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Bounding box canvas overlay
function drawBoxes(objects) {
    canvas.width = video.offsetWidth;
    canvas.height = video.offsetHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!objects || objects.length === 0) return;

    const scaleX = canvas.width / (video.videoWidth || canvas.width);
    const scaleY = canvas.height / (video.videoHeight || canvas.height);

    const COLORS = {
        'warn-critical': '#FF4444',
        'warn-close': '#FFB347',
        'warn-moderate': '#00D4FF',
        '': '#6C63FF',
    };

    objects.slice(0, 8).forEach(obj => {
        const [x1, y1, x2, y2] = obj.box;
        const sx1 = x1 * scaleX, sy1 = y1 * scaleY;
        const sw = (x2 - x1) * scaleX, sh = (y2 - y1) * scaleY;
        const color = COLORS[getWarnClass(obj.distance)];

        ctx.shadowColor = color; ctx.shadowBlur = 10;
        ctx.strokeStyle = color; ctx.lineWidth = 2.5;
        ctx.strokeRect(sx1, sy1, sw, sh);
        ctx.shadowBlur = 0;

        const label = `${obj.label} (${obj.distance})`;
        ctx.font = 'bold 11px Inter, sans-serif';
        const tw = ctx.measureText(label).width + 10;
        ctx.fillStyle = color;
        ctx.fillRect(sx1 - 1, sy1 - 20, tw, 20);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, sx1 + 4, sy1 - 5);
    });
}

// Tab switching
function switchTab(tabName) {
    activeTab = tabName;
    document.querySelectorAll('.tab').forEach(t => {
        const a = t.dataset.tab === tabName;
        t.classList.toggle('active', a);
        t.setAttribute('aria-selected', a);
    });
    Object.entries(panels).forEach(([name, panel]) => {
        const a = name === tabName;
        panel.classList.toggle('active', a);
        panel.hidden = !a;
    });
    if (tabName !== 'obstacle') ctx.clearRect(0, 0, canvas.width, canvas.height);
}

document.querySelectorAll('.tab').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

// Quick question chips
document.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => {
        document.getElementById('vqaQuestion').value = chip.dataset.q;
    });
});

// Button listeners

startCameraBtn.addEventListener('click', startCamera);
stopCameraBtn.addEventListener('click', stopCamera);
switchCameraBtn.addEventListener('click', switchCamera);
realtimeBtn.addEventListener('click', toggleStreaming);
document.getElementById('detectBtn').addEventListener('click', doDetect);
document.getElementById('ocrBtn').addEventListener('click', doOCR);
document.getElementById('vqaBtn').addEventListener('click', doVQA);

// Keyboard shortcuts

document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    switch (e.key) {
        case ' ': case 'Enter':
            e.preventDefault();
            if (activeTab === 'obstacle') doDetect();
            else if (activeTab === 'ocr') doOCR();
            else doVQA();
            break;
        case '1': switchTab('obstacle'); break;
        case '2': switchTab('ocr'); break;
        case '3': switchTab('vqa'); break;
        case 'l': case 'L': if (stream) toggleStreaming(); break;
        case 's': case 'S': if (stream) switchCamera(); break;
        case 'r': case 'R': if (lastAudioB64) audioPlayer.play(); break;
    }
});

// Init

panels.ocr.hidden = true;
panels.vqa.hidden = true;

// Auto-start camera if permission already granted
(async () => {
    try {
        const perm = await navigator.permissions.query({ name: 'camera' });
        if (perm.state === 'granted') await startCamera();
    } catch (_) { /* Permissions API not supported */ }
})();
