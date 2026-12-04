"""Convert NEU-DET Pascal VOC XML dataset into stratified YOLO format."""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import yaml

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, img_w: float, img_h: float
) -> tuple[float, float, float, float]:
    """Convert Pascal VOC (xmin, ymin, xmax, ymax) to normalized YOLO (xc, yc, w, h)."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid image size: {img_w}x{img_h}")
    xmin = max(0.0, min(xmin, img_w))
    xmax = max(0.0, min(xmax, img_w))
    ymin = max(0.0, min(ymin, img_h))
    ymax = max(0.0, min(ymax, img_h))
    w = max(0.0, xmax - xmin)
    h = max(0.0, ymax - ymin)
    xc = xmin + w / 2.0
    yc = ymin + h / 2.0
    return (xc / img_w, yc / img_h, w / img_w, h / img_h)


def parse_voc_xml(xml_path: Path) -> tuple[str, list[tuple[int, float, float, float, float]]]:
    """Parse a Pascal VOC XML annotation file into YOLO label tuples."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    img_w = float(size.findtext("width", "0"))
    img_h = float(size.findtext("height", "0"))

    labels: list[tuple[int, float, float, float, float]] = []
    primary_class = ""
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASS_TO_ID:
            continue
        if not primary_class:
            primary_class = name
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = float(bbox.findtext("xmin", "0"))
        ymin = float(bbox.findtext("ymin", "0"))
        xmax = float(bbox.findtext("xmax", "0"))
        ymax = float(bbox.findtext("ymax", "0"))
        xc, yc, w, h = voc_box_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
        if w > 0 and h > 0:
            labels.append((CLASS_TO_ID[name], xc, yc, w, h))
    return primary_class, labels


def find_image_for_stem(stem: str, image_index: dict[str, Path]) -> Path | None:
    return image_index.get(stem)


def collect_samples(extracted_dir: Path) -> list[tuple[str, Path, list[tuple[int, float, float, float, float]]]]:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_index: dict[str, Path] = {}
    for p in extracted_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in image_exts:
            image_index[p.stem] = p

    samples: list[tuple[str, Path, list[tuple[int, float, float, float, float]]]] = []
    seen_stems: set[str] = set()
    for xml_path in sorted(extracted_dir.rglob("*.xml")):
        stem = xml_path.stem
        if stem in seen_stems:
            continue
        img_path = find_image_for_stem(stem, image_index)
        if img_path is None:
            continue
        primary_class, labels = parse_voc_xml(xml_path)
        if not labels or not primary_class:
            continue
        seen_stems.add(stem)
        samples.append((primary_class, img_path, labels))
    return samples


def stratified_split(
    samples: Iterable[tuple[str, Path, list[tuple[int, float, float, float, float]]]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[tuple[str, Path, list[tuple[int, float, float, float, float]]]]]:
    rng = random.Random(seed)
    by_class: dict[str, list[tuple[str, Path, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)
    for item in samples:
        by_class[item[0]].append(item)

    splits: dict[str, list[tuple[str, Path, list[tuple[int, float, float, float, float]]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for cls_name in sorted(by_class):
        items = by_class[cls_name]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])
    return splits


def prepare_dataset(raw_zip: Path, out_dir: Path, seed: int = 42) -> Path:
    extract_dir = raw_zip.parent / "extracted"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(raw_zip, "r") as zf:
            zf.extractall(extract_dir)

    samples = collect_samples(extract_dir)
    if not samples:
        raise RuntimeError(f"No valid VOC XML + image pairs found under {extract_dir}")

    splits = stratified_split(samples, train_ratio=0.7, val_ratio=0.15, seed=seed)

    if out_dir.exists():
        shutil.rmtree(out_dir)

    summary: dict[str, int] = {}
    for split_name, items in splits.items():
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        summary[split_name] = len(items)

        for _, img_path, labels in items:
            shutil.copy2(img_path, img_dir / img_path.name)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            lines = [f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cid, xc, yc, w, h in labels]
            lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml_path = out_dir / "dataset.yaml"
    cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Prepared NEU-DET YOLO dataset at {out_dir}: {summary} (total={sum(summary.values())})")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NEU-DET dataset in YOLO format.")
    parser.add_argument("--raw-zip", type=Path, default=Path("data/raw/neu-det.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/neu_det_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset(args.raw_zip, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
