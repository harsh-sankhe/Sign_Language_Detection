const video = document.getElementById('videoElement');
const canvas = document.getElementById('canvasElement');
const ctx = canvas.getContext('2d');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const clearBtn = document.getElementById('clearBtn');
const speakBtn = document.getElementById('speakBtn');
const voiceSelect = document.getElementById('voiceSelect');

const sentenceText = document.getElementById('sentenceText');
const currentWordEl = document.getElementById('currentWord');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceText = document.getElementById('confidenceText');
const historyList = document.getElementById('historyList');

const avatarContainer = document.getElementById('avatarContainer');
const avatar = document.querySelector('.avatar');
const speechBubble = document.getElementById('speechBubble');
const loadingOverlay = document.getElementById('loadingOverlay');
const errorOverlay = document.getElementById('errorOverlay');

let stream = null;
let captureInterval = null;
let isProcessing = false;

// Sentence Builder State
let sentence = [];
let lastStableWord = "";
let lastCaptureTime = 0;
let pauseTimeout = null;

const API_URL = "http://127.0.0.1:8000/predict";
const CAPTURE_INTERVAL_MS = 150; // 150ms for faster frame processing
const PAUSE_DURATION_MS = 2000; // 2 seconds

// Voice Synthesis Setup
let synth = window.speechSynthesis;
let voices = [];

function populateVoiceList() {
    voices = synth.getVoices();
    // Default fallback to any if no match
}

populateVoiceList();
if (speechSynthesis.onvoiceschanged !== undefined) {
    speechSynthesis.onvoiceschanged = populateVoiceList;
}

// Camera Controls
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 640 }, 
                height: { ideal: 480 } 
            } 
        });
        video.srcObject = stream;
        video.play(); // Explicitly play video to ensure frames are captured
        
        // Set canvas size same as video
        video.onloadedmetadata = () => {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        };

        startBtn.disabled = true;
        stopBtn.disabled = false;
        errorOverlay.classList.add('hidden');
        
        // Start capturing
        captureInterval = setInterval(processFrame, CAPTURE_INTERVAL_MS);
    } catch (err) {
        console.error("Camera access denied:", err);
        errorOverlay.classList.remove('hidden');
        errorOverlay.textContent = "Camera access required";
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        video.srcObject = null;
    }
    if (captureInterval) {
        clearInterval(captureInterval);
    }
    startBtn.disabled = false;
    stopBtn.disabled = true;
    
    // Reset UI
    currentWordEl.textContent = "-";
    confidenceFill.style.width = "0%";
    confidenceText.textContent = "0%";
}

// Main Frame Processing
async function processFrame() {
    if (isProcessing || !stream || video.readyState !== 4) return;
    isProcessing = true;

    try {
        if (canvas.width === 0 || canvas.height === 0) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const base64Data = canvas.toDataURL('image/jpeg', 0.8);

        const isDebug = document.getElementById('debugToggle') ? document.getElementById('debugToggle').checked : false;

        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_base64: base64Data, debug: isDebug })
        });

        if (!response.ok) throw new Error("API Error");

        const result = await response.json();
        updateUI(result);

    } catch (error) {
        console.error("Processing error:", error);
    } finally {
        isProcessing = false;
    }
}

function updateUI(data) {
    const { word, confidence, stable, debug_image } = data;

    // Update debug image if available
    if (debug_image) {
        const debugImgEl = document.getElementById('debugImg');
        if (debugImgEl) debugImgEl.src = 'data:image/jpeg;base64,' + debug_image;
    }

    // Update confidence bar
    const confPercent = Math.round((confidence || 0) * 100);
    confidenceFill.style.width = `${confPercent}%`;
    confidenceText.textContent = `${confPercent}%`;

    if (word) {
        currentWordEl.textContent = word;
    } else {
        currentWordEl.textContent = "-";
    }

    if (stable && word) {
        const currentTime = Date.now();
        // Mimic original test.py: allow same word after 1.5s cooldown
        if (word !== lastStableWord || (currentTime - lastCaptureTime > 1500)) {
            sentence.push(word);
            lastStableWord = word;
            lastCaptureTime = currentTime;
            updateSentenceDisplay();
            
            // Reset pause timeout every time we get a stable word
            resetPauseTimeout();
        }
    }
}

function updateSentenceDisplay() {
    if (sentence.length > 0) {
        sentenceText.textContent = sentence.join(" ");
        sentenceText.classList.remove('placeholder');
    } else {
        sentenceText.textContent = "Waiting for gestures...";
        sentenceText.classList.add('placeholder');
    }
}

function resetPauseTimeout() {
    if (pauseTimeout) clearTimeout(pauseTimeout);
    pauseTimeout = setTimeout(() => {
        // If pause detected and sentence is not empty, speak it
        if (sentence.length > 0) {
            speakAndClear();
        }
    }, PAUSE_DURATION_MS);
}

// Speech and Avatar Logic
function speakAndClear() {
    if (sentence.length === 0 || synth.speaking) return;

    const textToSpeak = sentence.join(" ");
    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    
    // Voice selection
    const pref = voiceSelect.value;
    let selectedVoice = voices.find(v => v.name.toLowerCase().includes(pref));
    if (!selectedVoice && voices.length > 0) {
        selectedVoice = pref === "female" ? voices[0] : voices[voices.length-1]; 
    }
    if (selectedVoice) {
        utterance.voice = selectedVoice;
    }

    // Avatar animation sync
    utterance.onstart = () => {
        avatar.classList.add('speaking');
        speechBubble.classList.remove('hidden');
        speechBubble.textContent = textToSpeak;
    };

    utterance.onend = () => {
        avatar.classList.remove('speaking');
        speechBubble.classList.add('hidden');
        addToHistory(textToSpeak);
        clearSentence();
    };

    synth.speak(utterance);
}

function clearSentence() {
    sentence = [];
    lastStableWord = "";
    lastCaptureTime = 0;
    if (pauseTimeout) clearTimeout(pauseTimeout);
    updateSentenceDisplay();
}

function addToHistory(text) {
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const item = document.createElement('div');
    item.className = 'history-item';
    item.innerHTML = `<span class="timestamp">${time}</span>${text}`;
    historyList.prepend(item);
}

// Event Listeners
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', stopCamera);
clearBtn.addEventListener('click', clearSentence);
speakBtn.addEventListener('click', speakAndClear);

document.addEventListener('keydown', (e) => {
    if (e.key.toLowerCase() === 'c') {
        clearSentence();
    }
});

// Debug Toggle Logic
const debugToggle = document.getElementById('debugToggle');
const debugView = document.getElementById('debugView');
if (debugToggle && debugView) {
    debugToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            debugView.classList.remove('hidden');
        } else {
            debugView.classList.add('hidden');
        }
    });
}
