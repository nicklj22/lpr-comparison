import time
from pathlib import Path

import cv2
import numpy as np
import torch

from app.schemas import ModelResult
from app.services.rpnet_model import build_rpnet, INPUT_SIZE
from app.services.lprnet_model import CHARS, BLANK

_ROOT    = Path(__file__).resolve().parents[3]
_DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
_model   = None


def _load_model():
    global _model
    if _model is not None:
        return
    weights = _ROOT / "weights" / "rpnet_indonesia.pth"
    if not weights.exists():
        raise FileNotFoundError(f"RPNet weights not found: {weights}")
    _model = build_rpnet().to(_DEVICE)
    _model.load_state_dict(torch.load(str(weights), map_location=_DEVICE, weights_only=True))
    _model.eval()


def predict(image_bytes: bytes) -> ModelResult:
    _load_model()
    start = time.perf_counter()

    img = _bytes_to_cv2(image_bytes)
    plate_text, confidence = _rpnet_infer(img)

    elapsed_ms = (time.perf_counter() - start) * 1000
    return ModelResult(
        plate_text=plate_text,
        confidence=round(confidence, 4),
        inference_time_ms=round(elapsed_ms, 2),
        enhanced=False,
    )


def _bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _rpnet_infer(img: np.ndarray) -> tuple[str, float]:
    rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE))
    tensor  = torch.from_numpy(resized).permute(2, 0, 1).float()
    tensor  = (tensor / 127.5) - 1.0
    tensor  = tensor.unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        logits = _model(tensor)   # (1, NUM_CLASSES, W)

    probs = torch.softmax(logits[0], dim=0)
    preds = logits[0].argmax(dim=0).tolist()

    chars, prev, char_confs = [], -1, []
    for t, p in enumerate(preds):
        if p != prev and p != BLANK:
            chars.append(CHARS[p])
            char_confs.append(float(probs[p, t]))
        prev = p

    text = "".join(chars)
    conf = float(np.mean(char_confs)) if char_confs else 0.0
    return text, conf
