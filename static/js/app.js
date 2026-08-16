const video = document.getElementById('camera');
const canvas = document.getElementById('frame');
const ctx = canvas.getContext('2d');
const gesture = document.getElementById('gesture');
const confidence = document.getElementById('confidence');
const sentenceEl = document.getElementById('sentence');
const statusEl = document.getElementById('status');

let stream = null;
let timer = null;
let words = [];
let lastWord = null;
let lastCommit = 0;
const cooldownMs = 1200;
const controls = new Set(['START', 'STOP', 'NEUTRAL', 'IDLE']);

async function startCamera() {
  if (stream) return;
  stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  video.srcObject = stream;
  statusEl.textContent = 'Camera active';
  timer = setInterval(predictFrame, 250);
}

function stopCamera() {
  clearInterval(timer);
  timer = null;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  statusEl.textContent = 'Camera stopped';
}

async function predictFrame() {
  if (!stream || video.videoWidth === 0) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const image = canvas.toDataURL('image/jpeg', 0.72);

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ image })
    });
    const data = await res.json();
    const label = data.stable_label || data.label || 'IDLE';
    gesture.textContent = label;
    confidence.textContent = `Confidence: ${Math.round((data.confidence || 0) * 100)}%`;

    const now = Date.now();
    if (!controls.has(label) && label !== lastWord && now - lastCommit >= cooldownMs) {
      words.push(label);
      lastWord = label;
      lastCommit = now;
      renderSentence();
    }
    if (label === 'NEUTRAL' || label === 'IDLE') lastWord = null;
  } catch (e) {
    statusEl.textContent = 'Prediction error';
  }
}

function renderSentence() {
  sentenceEl.textContent = words.length ? words.join(' ') : 'Waiting…';
}

document.getElementById('start').onclick = startCamera;
document.getElementById('stop').onclick = stopCamera;
document.getElementById('undo').onclick = () => { words.pop(); renderSentence(); };
document.getElementById('clear').onclick = () => { words = []; lastWord = null; renderSentence(); };

document.addEventListener('keydown', e => {
  if (e.key.toLowerCase() === 'z') { words.pop(); renderSentence(); }
  if (e.key.toLowerCase() === 'c') { words = []; lastWord = null; renderSentence(); }
});
