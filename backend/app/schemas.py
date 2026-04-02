from pydantic import BaseModel
from typing import Optional


class ModelResult(BaseModel):
    plate_text: str
    confidence: float      # 0.0 – 1.0
    inference_time_ms: float
    enhanced: bool         # True = IAE-M dehazing applied (YOLOv8+LPRNet only)


class CompareResponse(BaseModel):
    yolov8_lprnet: ModelResult
    rpnet: ModelResult
    cer_yolov8_lprnet: Optional[float] = None   # None when no ground truth supplied
    cer_rpnet: Optional[float] = None
    winner: str                                  # "yolov8_lprnet" | "rpnet"
