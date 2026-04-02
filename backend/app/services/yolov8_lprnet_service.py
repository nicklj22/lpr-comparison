import time
from pathlib import Path

import cv2
import numpy as np
import torch

from app.schemas import ModelResult
from app.services.lprnet_model import build_lprnet, CHARS, BLANK

from ultralytics import YOLO

_ROOT      = Path(__file__).resolve().parents[3]
_DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
_detector  = None
_lprnet    = None
LPRNET_W, LPRNET_H = 94, 24


def _load_models():
    global _detector, _lprnet
    if _detector is not None:
        return
    _detector = YOLO(str(_ROOT / "weights" / "best.pt"))
    _detector.overrides["verbose"] = False
    _lprnet = build_lprnet().to(_DEVICE)
    _lprnet.load_state_dict(
        torch.load(str(_ROOT / "weights" / "lprnet_indonesia.pth"),
                   map_location=_DEVICE, weights_only=True)
    )
    _lprnet.eval()


def predict(image_bytes: bytes) -> ModelResult:
    start = time.perf_counter()

    _load_models()
    img = _bytes_to_cv2(image_bytes)
    crops = _detect_plates(img)

    if not crops:
        plate_text, confidence = "", 0.0
    else:
        best = max(crops, key=lambda c: c["conf"])
        plate_text, confidence = _lprnet_read(best["image"])

    elapsed_ms = (time.perf_counter() - start) * 1000

    return ModelResult(
        plate_text=plate_text,
        confidence=round(confidence, 4),
        inference_time_ms=round(elapsed_ms, 2),
        enhanced=False,   # IAE-M not yet implemented
    )


# Helpers

def _bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _detect_plates(img: np.ndarray) -> list[dict]:
    """Run YOLOv8s and return list of {'image': crop_ndarray, 'conf': float}."""
    results = _detector(img)[0]
    crops = []
    h, w = img.shape[:2]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append({"image": crop, "conf": float(box.conf[0])})
    return crops


def _lprnet_read(crop: np.ndarray) -> tuple[str, float]:
    """Resize crop to 94×24, run LPRNet, greedy-decode CTC. Returns (text, conf)."""
    # Preprocess: BGR→RGB, resize, normalize to [-1, 1]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (LPRNET_W, LPRNET_H))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float()  # (3, H, W)
    tensor = (tensor / 127.5) - 1.0
    tensor = tensor.unsqueeze(0).to(_DEVICE)                      # (1, 3, H, W)

    with torch.no_grad():
        logits = _lprnet(tensor)                                   # (1, num_classes, W)

    # Greedy CTC decode
    probs = torch.softmax(logits[0], dim=0)                        # (num_classes, W)
    preds = logits[0].argmax(dim=0).tolist()                       # (W,)

    chars, prev = [], -1
    char_confs = []
    for t, p in enumerate(preds):
        if p != prev and p != BLANK:
            chars.append(CHARS[p])
            char_confs.append(float(probs[p, t]))
        prev = p

    text = "".join(chars)
    conf = float(np.mean(char_confs)) if char_confs else 0.0
    return text, conf
