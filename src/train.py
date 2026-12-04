"""Train and evaluate YOLOv8n on NEU-DET steel surface defect dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def train_and_evaluate(
    data_yaml: Path,
    epochs: int = 40,
    imgsz: int = 320,
    batch: int = 16,
    device: str | int = 0,
    project_dir: Path = Path("runs/detect"),
    run_name: str = "neu_det_yolov8n",
) -> dict:
    use_device = device if torch.cuda.is_available() else "cpu"
    print(f"Training YOLOv8n on device={use_device} (CUDA available={torch.cuda.is_available()})")

    model = YOLO("yolov8n.pt")
    train_start = time.perf_counter()
    train_res = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=use_device,
        workers=2,
        patience=15,
        seed=42,
        project=str(project_dir.resolve()),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    train_seconds = round(time.perf_counter() - train_start, 2)

    run_dir = Path(train_res.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    exported_best = models_dir / "best.pt"
    shutil.copy2(best_pt, exported_best)

    best_model = YOLO(str(exported_best))
    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=use_device,
        workers=2,
        project=str(project_dir.resolve()),
        name=f"{run_name}_test",
        exist_ok=True,
    )

    names = best_model.names
    per_class_ap50 = {}
    for idx, ap in enumerate(test_metrics.box.ap50):
        per_class_ap50[names[idx]] = round(float(ap), 4)

    speed = test_metrics.speed or {}
    summary = {
        "model": "yolov8n",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "train_seconds": train_seconds,
        "test_metrics": {
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "per_class_ap50": per_class_ap50,
            "inference_ms_per_image": round(float(speed.get("inference", 0.0)), 2),
        },
    }

    docs_assets = Path("docs/assets")
    docs_assets.mkdir(parents=True, exist_ok=True)
    test_dir = Path(test_metrics.save_dir)
    for fname in ("confusion_matrix_normalized.png", "val_batch0_pred.jpg", "PR_curve.png"):
        src = test_dir / fname
        if src.exists():
            shutil.copy2(src, docs_assets / fname)
    for fname in ("results.png",):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, docs_assets / fname)

    metrics_path = Path("docs/metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Evaluation summary:\n", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLOv8n on NEU-DET.")
    parser.add_argument("--data", type=Path, default=Path("data/neu_det_yolo/dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train_and_evaluate(args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)


if __name__ == "__main__":
    main()
