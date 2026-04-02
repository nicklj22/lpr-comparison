from typing import Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.schemas import CompareResponse, ModelResult
from app.services.yolov8_lprnet_service import predict as yolo_predict
from app.services.rpnet_service import predict as rpnet_predict
from app.services.metrics_service import compute_cer

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(title="LPR Indonesia MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/compare", response_model=CompareResponse)
async def compare(
    file: UploadFile = File(...),
    ground_truth: Optional[str] = Form(None),
):
    image_bytes = await file.read()

    yolo_result: ModelResult = yolo_predict(image_bytes)
    rpnet_result: ModelResult = rpnet_predict(image_bytes)

    cer_yolo: Optional[float] = None
    cer_rpnet: Optional[float] = None

    if ground_truth and ground_truth.strip():
        gt = ground_truth.strip()
        cer_yolo = compute_cer(yolo_result.plate_text, gt)
        cer_rpnet = compute_cer(rpnet_result.plate_text, gt)

    # Winner = lower CER if available, else higher confidence
    if cer_yolo is not None and cer_rpnet is not None:
        winner = "yolov8_lprnet" if cer_yolo <= cer_rpnet else "rpnet"
    else:
        winner = (
            "yolov8_lprnet"
            if yolo_result.confidence >= rpnet_result.confidence
            else "rpnet"
        )

    return CompareResponse(
        yolov8_lprnet=yolo_result,
        rpnet=rpnet_result,
        cer_yolov8_lprnet=cer_yolo,
        cer_rpnet=cer_rpnet,
        winner=winner,
    )


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
