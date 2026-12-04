# NEU-DET Steel Surface Defect Detection & Inference API

An end-to-end industrial computer vision pipeline for steel surface defect detection using **YOLOv8n** trained on the **NEU-DET** dataset (6 defect classes, 1,800 images), served via **FastAPI** and verified with automated **pytest** tests.

## Pipeline Overview

1. **Data Preparation (`src/prepare_data.py`)**: Parses Pascal VOC XML annotations, validates bounding boxes, applies a reproducible stratified `70% / 15% / 15%` split (`1260 train / 270 val / 270 test`, seed `42`), and exports normalized YOLO labels and `dataset.yaml`.
2. **Model Training & Evaluation (`src/train.py`)**: Fine-tunes `yolov8n.pt` on GPU (`imgsz=320`, `batch=16`, `epochs=40`), evaluates strictly on the held-out `test` split, and exports structured metrics (`docs/metrics.json`) plus diagnostic plots.
3. **Inference Service (`src/app.py`)**: FastAPI REST service exposing:
   - `GET /health` — model readiness and class metadata
   - `POST /predict` — returns structured JSON detections (`class_id`, `class_name`, `confidence`, `bbox_xyxy`, `inference_ms`) with configurable `conf` and `iou` thresholds
   - `POST /predict/annotated` — returns a JPEG image with rendered bounding boxes and labels
4. **Automated Testing (`tests/test_api.py`)**: `pytest` suite covering VOC-to-YOLO coordinate conversion, boundary clamping, health checks, valid inference, annotated image output, and error handling (`400`/`422`).

## Held-Out Test Set Results (270 Images, 634 Instances)

Trained on **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)** for 40 epochs (`0.074 h`).

| Metric | Value |
| --- | --- |
| **mAP@0.5** | **0.747** |
| **mAP@0.5:0.95** | **0.430** |
| **Precision** | **0.638** |
| **Recall** | **0.745** |
| **GPU Inference Latency** | **1.82 ms / image** |

### Per-Class AP@0.5

| Defect Class | AP@0.5 | Precision | Recall |
| --- | --- | --- | --- |
| `scratches` | 0.921 | 0.642 | 0.959 |
| `patches` | 0.914 | 0.736 | 0.897 |
| `inclusion` | 0.831 | 0.634 | 0.847 |
| `pitted_surface` | 0.805 | 0.774 | 0.750 |
| `rolled-in_scale` | 0.571 | 0.496 | 0.644 |
| `crazing` | 0.440 | 0.543 | 0.371 |

> **Error Analysis**: High-contrast defects (`scratches`, `patches`, `inclusion`, `pitted_surface`) achieve 0.80–0.92 AP@0.5, whereas fine-textured, low-contrast `crazing` (0.440) and `rolled-in_scale` (0.571) remain the main failure modes and are prime targets for higher input resolution or contrast augmentation.

### Visual Diagnostics

![Test Predictions](docs/assets/val_batch0_pred.jpg)
![Normalized Confusion Matrix](docs/assets/confusion_matrix_normalized.png)

## Quickstart

```bash
# 1. Install dependencies (PyTorch CUDA + project requirements)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. Prepare NEU-DET dataset (place neu-det.zip under data/raw/)
python -m src.prepare_data

# 3. Train and evaluate YOLOv8n
python -m src.train --epochs 40 --imgsz 320 --batch 16

# 4. Run inference API
uvicorn src.app:app --host 0.0.0.0 --port 8000

# 5. Run automated tests
pytest -v
```

### Example API Request

```bash
curl -X POST "http://127.0.0.1:8000/predict?conf=0.25&iou=0.45" \
  -F "file=@sample.jpg"
```

## Project Structure

```text
neu-det-yolo-api/
├── src/
│   ├── prepare_data.py   # VOC XML -> stratified YOLO dataset converter
│   ├── train.py          # YOLOv8n training & held-out test evaluation
│   └── app.py            # FastAPI inference endpoints
├── tests/
│   └── test_api.py       # Unit & API tests (pytest)
├── docs/
│   ├── metrics.json      # Reproducible test set metrics
│   └── assets/           # Confusion matrix, curves, sample predictions
├── requirements.txt
└── README.md
```
