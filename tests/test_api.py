"""Automated tests for data conversion and FastAPI inference endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.app import app, detector
from src.prepare_data import CLASSES, voc_box_to_yolo

client = TestClient(app)


def _make_test_jpeg_bytes(size: tuple[int, int] = (200, 200)) -> bytes:
    img = Image.new("RGB", size, color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_voc_box_to_yolo_normalization() -> None:
    xc, yc, w, h = voc_box_to_yolo(20, 40, 120, 140, 200, 200)
    assert pytest.approx(xc, abs=1e-6) == 0.35
    assert pytest.approx(yc, abs=1e-6) == 0.45
    assert pytest.approx(w, abs=1e-6) == 0.50
    assert pytest.approx(h, abs=1e-6) == 0.50


def test_voc_box_to_yolo_clamps_out_of_bounds() -> None:
    xc, yc, w, h = voc_box_to_yolo(-10, -5, 250, 220, 200, 200)
    assert (xc, yc, w, h) == (0.5, 0.5, 1.0, 1.0)


def test_voc_box_to_yolo_rejects_invalid_size() -> None:
    with pytest.raises(ValueError):
        voc_box_to_yolo(0, 0, 10, 10, 0, 200)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"
    assert body["classes"] == CLASSES


def test_predict_valid_image() -> None:
    sample_dir = Path("data/neu_det_yolo/images/test")
    sample_images = sorted(sample_dir.glob("*.jpg"))
    raw = sample_images[0].read_bytes() if sample_images else _make_test_jpeg_bytes()

    resp = client.post(
        "/predict",
        params={"conf": 0.25, "iou": 0.45},
        files={"file": ("sample.jpg", raw, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "sample.jpg"
    assert body["width"] > 0 and body["height"] > 0
    assert body["inference_ms"] >= 0
    assert body["defect_count"] == len(body["detections"])
    for det in body["detections"]:
        assert det["class_name"] in CLASSES
        assert 0.0 <= det["confidence"] <= 1.0
        assert len(det["bbox_xyxy"]) == 4


def test_predict_rejects_invalid_image() -> None:
    resp = client.post(
        "/predict",
        files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_predict_rejects_empty_file() -> None:
    resp = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_predict_rejects_invalid_conf_param() -> None:
    resp = client.post(
        "/predict",
        params={"conf": 1.5},
        files={"file": ("sample.jpg", _make_test_jpeg_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 422


def test_predict_annotated_returns_jpeg() -> None:
    resp = client.post(
        "/predict/annotated",
        files={"file": ("sample.jpg", _make_test_jpeg_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    img = Image.open(io.BytesIO(resp.content))
    assert img.size == (200, 200)
