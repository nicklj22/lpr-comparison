const API_URL = 'http://localhost:8000/compare';

const uploadInput  = document.getElementById('upload');
const preview      = document.getElementById('preview');
const compareBtn   = document.getElementById('compareBtn');
const spinner      = document.getElementById('spinner');
const errorMsg     = document.getElementById('error-msg');
const resultsCard  = document.getElementById('results');
const winnerBanner = document.getElementById('winner-banner');
const dropzone     = document.getElementById('dropzone');

// ── File selection ──────────────────────────────────────────────────────────

uploadInput.addEventListener('change', () => {
  const file = uploadInput.files[0];
  if (file) loadPreview(file);
});

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.style.borderColor = '#4f8ef7';
});

dropzone.addEventListener('dragleave', () => {
  dropzone.style.borderColor = '#ccc';
});

dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.style.borderColor = '#ccc';
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) {
    // Sync to the input so FormData picks it up
    const dt = new DataTransfer();
    dt.items.add(file);
    uploadInput.files = dt.files;
    loadPreview(file);
  }
});

function loadPreview(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    preview.style.display = 'block';
  };
  reader.readAsDataURL(file);
  compareBtn.disabled = false;
  hideError();
  resultsCard.style.display = 'none';
}

// ── Compare ─────────────────────────────────────────────────────────────────

async function compare() {
  const file = uploadInput.files[0];
  if (!file) { showError('Please select an image first.'); return; }

  const gt = document.getElementById('ground-truth').value.trim();
  const form = new FormData();
  form.append('file', file);
  if (gt) form.append('ground_truth', gt);

  setLoading(true);
  hideError();

  try {
    const res = await fetch(API_URL, { method: 'POST', body: form });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(detail.detail || `Server error ${res.status}`);
    }
    const data = await res.json();
    renderResults(data);
  } catch (err) {
    showError(`Request failed: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

// ── Render ───────────────────────────────────────────────────────────────────

function renderResults(data) {
  const m1 = data.yolov8_lprnet;
  const m2 = data.rpnet;

  setText('text-m1', m1.plate_text);
  setText('conf-m1', `${(m1.confidence * 100).toFixed(1)} %`);
  setText('time-m1', `${m1.inference_time_ms.toFixed(1)} ms`);
  setText('cer-m1',  data.cer_yolov8_lprnet != null ? data.cer_yolov8_lprnet.toFixed(4) : 'N/A');
  setText('enh-m1',  m1.enhanced ? 'Yes (IAE-M)' : 'No');

  setText('text-m2', m2.plate_text);
  setText('conf-m2', `${(m2.confidence * 100).toFixed(1)} %`);
  setText('time-m2', `${m2.inference_time_ms.toFixed(1)} ms`);
  setText('cer-m2',  data.cer_rpnet != null ? data.cer_rpnet.toFixed(4) : 'N/A');
  setText('enh-m2',  m2.enhanced ? 'Yes' : 'No');

  // Highlight winning column cells
  const isYolo = data.winner === 'yolov8_lprnet';
  ['text', 'conf', 'time', 'cer'].forEach((row) => {
    document.getElementById(`${row}-m1`).className = isYolo  ? 'highlight' : '';
    document.getElementById(`${row}-m2`).className = !isYolo ? 'highlight' : '';
  });

  // Winner banner
  winnerBanner.textContent = isYolo
    ? 'Winner: YOLOv8s + LPRNet (IAE-M)'
    : 'Winner: RPNet';
  winnerBanner.className = `winner-banner ${isYolo ? 'winner-yolo' : 'winner-rpnet'}`;

  resultsCard.style.display = 'block';
}

// ── Helpers ──────────────────────────────────────────────────────────────────

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function setLoading(on) {
  compareBtn.disabled = on;
  compareBtn.textContent = on ? 'Running…' : 'Compare Models';
  spinner.style.display = on ? 'block' : 'none';
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.style.display = 'block';
}

function hideError() {
  errorMsg.style.display = 'none';
  errorMsg.textContent = '';
}
