"""FastAPI inference service for NEU-DET steel surface defect detection."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best.pt"))


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class PredictionResponse(BaseModel):
    filename: str
    width: int
    height: int
    inference_ms: float
    defect_count: int
    detections: list[Detection]


class DefectDetector:
    """Lazy wrapper around an Ultralytics YOLO model."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._model: Any = None

    def load(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model weights not found: {self.model_path}")
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def classes(self) -> list[str]:
        if self._model is None:
            return []
        names = self._model.names
        return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def predict(self, image: Image.Image, conf: float = 0.25, iou: float = 0.45):
        model = self.load()
        t0 = time.perf_counter()
        results = model.predict(source=image, conf=conf, iou=iou, verbose=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results[0], elapsed_ms


detector = DefectDetector()
app = FastAPI(
    title="NEU-DET Industrial Defect Detection API",
    version="1.0.0",
    description="YOLOv8n steel surface defect detection inference service.",
)


def _read_uploaded_image(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.") from exc


@app.get("/health")
def health() -> dict[str, Any]:
    weights_exist = detector.model_path.exists()
    if weights_exist and not detector.is_loaded:
        detector.load()
    return {
        "status": "ok" if detector.is_loaded else "model_missing",
        "model_path": str(detector.model_path),
        "model_loaded": detector.is_loaded,
        "classes": detector.classes,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.01, le=0.99),
    iou: float = Query(default=0.45, ge=0.05, le=0.95),
) -> PredictionResponse:
    image = _read_uploaded_image(await file.read())
    try:
        result, elapsed_ms = detector.predict(image, conf=conf, iou=iou)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    names = result.names
    detections: list[Detection] = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            score = round(float(box.conf.item()), 4)
            coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=names[cls_id] if isinstance(names, dict) else str(cls_id),
                    confidence=score,
                    bbox_xyxy=coords,
                )
            )

    return PredictionResponse(
        filename=file.filename or "unknown",
        width=image.width,
        height=image.height,
        inference_ms=elapsed_ms,
        defect_count=len(detections),
        detections=detections,
    )


@app.post("/predict/annotated")
async def predict_annotated(
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.01, le=0.99),
    iou: float = Query(default=0.45, ge=0.05, le=0.95),
) -> Response:
    image = _read_uploaded_image(await file.read())
    try:
        result, _ = detector.predict(image, conf=conf, iou=iou)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # result.plot() returns a BGR numpy array; convert to RGB for PIL JPEG output.
    plotted_bgr = result.plot()
    plotted_rgb = Image.fromarray(plotted_bgr[:, :, ::-1])
    buf = io.BytesIO()
    plotted_rgb.save(buf, format="JPEG", quality=92)
    return Response(content=buf.getvalue(), media_type="image/jpeg")
