"""
emotion_model.py - turns a cropped face into emotion probabilities.

Both the ready-made model (FER+) and a model you train yourself with
train_fer2013.py are ONNX files, so one small class runs either of them.
Every model here takes a grayscale face with raw pixel values 0-255, shaped
(1, 1, H, W), and returns one score per emotion.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# The 7 emotions the app shows, in the order it shows them.
EMOTIONS = ["happy", "sad", "angry", "surprised", "fear", "disgust", "neutral"]

# FER+ (Microsoft) is trained on FER-2013 faces relabeled by 10 people each.
# It outputs 8 classes; we drop "contempt" and rename the rest.
FERPLUS_LABELS = ["neutral", "happy", "surprised", "sad", "angry", "disgust", "fear", "contempt"]
FERPLUS_URLS = [
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
    "emotion_ferplus/model/emotion-ferplus-8.onnx",
    "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
]
MODELS_DIR = Path(__file__).resolve().parent / "models"
FERPLUS_PATH = MODELS_DIR / "emotion-ferplus-8.onnx"


def download_ferplus(dest: Path = FERPLUS_PATH) -> Path:
    """Download the pretrained FER+ model once (about 34 MB) and cache it."""
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in FERPLUS_URLS:
        try:
            print(f"Downloading pretrained emotion model from {url} ...")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < 1_000_000:  # got an error page, not a model
                tmp.unlink()
                raise RuntimeError("download was too small to be the model")
            tmp.rename(dest)
            print(f"Saved to {dest}")
            return dest
        except Exception as e:  # try the next mirror
            print(f"  failed: {e}")
    raise SystemExit(
        "Couldn't download the FER+ model. Download emotion-ferplus-8.onnx by hand "
        f"from one of these and put it at {dest}:\n  " + "\n  ".join(FERPLUS_URLS)
    )


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class EmotionModel:
    """Wraps an ONNX emotion classifier.

    labels: the model's own class names, in its output order. They're mapped
    onto EMOTIONS; any class not in EMOTIONS (like "contempt") is dropped and
    the remaining probabilities are renormalised to sum to 1.
    """

    def __init__(self, onnx_path: Path, labels: list[str], name: str):
        missing = [e for e in EMOTIONS if e not in labels]
        if missing:
            raise ValueError(f"the model's label list is missing {', '.join(missing)} "
                             f"(it needs all 7: {', '.join(EMOTIONS)})")
        onnx_path = Path(onnx_path)
        if not onnx_path.exists():
            raise FileNotFoundError(f"model file not found: {onnx_path}")
        self.name = name
        try:
            self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        except Exception as e:
            raise ValueError(f"couldn't load {onnx_path.name} as an ONNX model ({e})") from None
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Shape is (1, 1, H, W); H and W tell us what size to resize faces to.
        try:
            self.size = (int(inp.shape[3]), int(inp.shape[2]))
        except (TypeError, ValueError):
            raise ValueError(f"{onnx_path.name} has an unusual input shape {inp.shape}; "
                             "expected (1, 1, height, width)") from None
        # For each of our 7 EMOTIONS, which output index holds it.
        self.index = [labels.index(e) for e in EMOTIONS]

    @classmethod
    def pretrained(cls) -> "EmotionModel":
        return cls(download_ferplus(), FERPLUS_LABELS, "FER+ (pretrained)")

    @classmethod
    def custom(cls, onnx_path: str | Path) -> "EmotionModel":
        """Load a model made by train_fer2013.py (an .onnx with a .json beside it)."""
        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Can't find model file {onnx_path}")
        meta_path = onnx_path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Can't find {meta_path} - the label list that must sit beside "
                                    f"{onnx_path.name} (train_fer2013.py writes it for you)")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            labels = meta["labels"]
            if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
                raise TypeError("'labels' must be a list of emotion names")
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{meta_path} is not a valid label file ({e})") from None
        try:
            return cls(onnx_path, labels, f"custom ({onnx_path.name})")
        except ValueError as e:
            raise ValueError(f"{onnx_path.name}: {e}") from None

    def preprocess(self, face_gray: np.ndarray) -> np.ndarray:
        face = cv2.resize(face_gray, self.size, interpolation=cv2.INTER_AREA)
        return face.astype(np.float32)[None, None, :, :]  # -> (1, 1, H, W)

    def predict(self, face_gray: np.ndarray) -> np.ndarray:
        """Return probabilities for the 7 EMOTIONS (sums to 1)."""
        scores = self.session.run(None, {self.input_name: self.preprocess(face_gray)})[0][0]
        probs = softmax(scores.astype(np.float64))[self.index]
        return probs / probs.sum()
