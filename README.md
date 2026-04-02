# LPR Indonesia — Model Comparison

A web app that compares two license plate recognition approaches on Indonesian plates.

## Models

| Model | Approach | Val Accuracy |
|-------|----------|-------------|
| YOLOv8s + LPRNet | Two-stage: detect plate → read characters | 74.74% |
| RPNet | Single-pass CNN+CTC on full image | 86.72% |

## How It Works

1. Upload a vehicle image
2. Both models run inference simultaneously
3. Results are compared side by side (plate text, confidence, inference time, CER)
4. Winner is determined by CER if ground truth is provided, otherwise by confidence

## Setup

### 1. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Download weights

Download the following files and place them in a `weights/` folder at the project root:
Google drive link: https://drive.google.com/drive/folders/12gbHLq2aTPc3miq9H68ycWTGHy98hhdJ?usp=drive_link

| File | Description |
|------|-------------|
| `best.pt` | YOLOv8s plate detector |
| `lprnet_indonesia.pth` | LPRNet character recognizer |
| `rpnet_indonesia.pth` | RPNet single-pass model |

### 3. Run the server

```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. Open the app

Go to [http://localhost:8000](http://localhost:8000) in your browser.

## Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI app
│   │   ├── schemas.py            # Request/response models
│   │   └── services/
│   │       ├── yolov8_lprnet_service.py
│   │       ├── rpnet_service.py
│   │       ├── lprnet_model.py
│   │       ├── rpnet_model.py
│   │       └── metrics_service.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   └── main.js
└── weights/                      # Not included — download separately
```
