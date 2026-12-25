"""
fer2013_data.py - loads FER-2013 faces from the Kaggle folder layout or the original CSV.

Shared by train_fer2013.py and compare_models.py. Needs numpy, and Pillow only
when the faces are stored as image files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Folder names in the Kaggle download, in the same order as the CSV emotion numbers.
CLASS_DIRS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# The names the app uses, in the same order as CLASS_DIRS.
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprised"]
SIZE = 48


def load_folder(root: Path, split: str):
    """Read <root>/<split>/<emotion>/*.jpg|png into uint8 faces (N, 48, 48) and labels (N,)."""
    from PIL import Image
    root = Path(root)
    xs, ys = [], []
    for label, cls in enumerate(CLASS_DIRS):
        for f in sorted((root / split / cls).glob("*")):
            if f.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                img = Image.open(f).convert("L").resize((SIZE, SIZE))
                xs.append(np.asarray(img, np.uint8))
                ys.append(label)
    if not xs:
        raise SystemExit(f"No images found under {root / split}/<emotion>/")
    return np.stack(xs), np.array(ys)


def load_csv(path: Path, split: str):
    """Read the original fer2013.csv, keeping only the rows for 'train' or 'test'."""
    import csv
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    usage = {"train": {"Training"}, "test": {"PublicTest", "PrivateTest"}}[split]
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("Usage") in usage:
                xs.append(np.array(row["pixels"].split(), np.uint8).reshape(SIZE, SIZE))
                ys.append(int(row["emotion"]))  # csv uses the same 0-6 order as CLASS_DIRS
    if not xs:
        raise SystemExit(f"No {split} rows found in {path}")
    return np.stack(xs), np.array(ys)


def load_split(path, split: str):
    """Load 'train' or 'test' from a FER-2013 folder or from fer2013.csv."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Data path not found: {path}")
    return load_csv(path, split) if path.suffix.lower() == ".csv" else load_folder(path, split)
