"""
compare_models.py - put your trained model head to head with the pretrained FER+ model.

Both models are scored on the same FER-2013 test faces: overall accuracy, macro F1
(the average F1 score across the emotions, so rare emotions count as much as common
ones), and how often each emotion is recognised.

Run:
    python compare_models.py --data fer2013 --model my_emotion_model.onnx
    python compare_models.py --data fer2013 --model my_emotion_model.onnx --limit 500
    python compare_models.py --data fer2013 --model my_emotion_model.onnx --out comparison.md

Needs requirements.txt plus pillow from requirements-train.txt. PyTorch is not needed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from emotion_model import EMOTIONS, EmotionModel
from fer2013_data import LABELS, load_split


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred)) if y_true.size else 0.0


def confusion_matrix(y_true, y_pred, n_classes: int = len(EMOTIONS)) -> np.ndarray:
    """cm[true, predicted] = number of faces. Both sides use EMOTIONS order."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    return cm


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    """For each class: of all faces that really have it, how many did we get right?"""
    rows = cm.sum(axis=1)
    return np.divide(np.diag(cm), rows, out=np.zeros(len(rows), dtype=float), where=rows > 0)


def macro_f1(y_true, y_pred, n_classes: int = len(EMOTIONS)) -> float:
    """Mean F1 over the classes that appear in y_true or y_pred (0 for a class that is never right)."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    true_sum = cm.sum(axis=1).astype(float)
    present = (pred_sum + true_sum) > 0
    if not present.any():
        return 0.0
    precision = np.divide(tp, pred_sum, out=np.zeros(n_classes), where=pred_sum > 0)
    recall = np.divide(tp, true_sum, out=np.zeros(n_classes), where=true_sum > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(n_classes), where=denom > 0)
    return float(f1[present].mean())


def score(y_true, y_pred, n_classes: int = len(EMOTIONS)) -> dict:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "recall": per_class_recall(cm),
        "confusion": cm,
    }


def to_emotion_index(y_labels) -> np.ndarray:
    """FER-2013 loader labels (angry, disgust, fear, ...) -> the app's EMOTIONS order."""
    lut = np.array([EMOTIONS.index(name) for name in LABELS], dtype=int)
    return lut[np.asarray(y_labels, dtype=int)]


def predict_all(model, images) -> np.ndarray:
    """Predicted emotion index (in EMOTIONS order) for every face image."""
    preds = np.empty(len(images), dtype=int)
    for i, img in enumerate(images):
        preds[i] = int(np.argmax(model.predict(img)))
    return preds


def format_markdown(results: list[dict], n_faces: int) -> str:
    """Build the Markdown comparison tables from a list of score() dicts with 'model' added."""
    names = [r["model"] for r in results]
    lines = [
        f"Scores on {n_faces} FER-2013 test faces.",
        "",
        "## Overall",
        "",
        "| Model | Accuracy | Macro F1 |",
        "|---|---:|---:|",
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['accuracy'] * 100:.1f}% | {r['macro_f1']:.3f} |")
    lines += ["", "## Recognition rate for each emotion (recall)", "",
              "| Emotion | " + " | ".join(names) + " |",
              "|---|" + "---:|" * len(names)]
    for i, emo in enumerate(EMOTIONS):
        cells = " | ".join(f"{r['recall'][i] * 100:.1f}%" for r in results)
        lines.append(f"| {emo} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare your trained model with FER+ on the FER-2013 test set.")
    p.add_argument("--data", required=True, help="fer2013 folder (with train/ and test/) or fer2013.csv")
    p.add_argument("--model", required=True, help="your .onnx model from train_fer2013.py (its .json must sit beside it)")
    p.add_argument("--limit", type=int, default=0, metavar="N", help="use only the first N test faces (0 = all)")
    p.add_argument("--out", metavar="FILE.md", help="also save the comparison tables as a Markdown file")
    args = p.parse_args(argv)

    x, y = load_split(Path(args.data), "test")
    if args.limit and args.limit > 0:
        x, y = x[:args.limit], y[:args.limit]
    y_true = to_emotion_index(y)
    print(f"Test faces: {len(y_true)}")

    try:
        models = [EmotionModel.pretrained(), EmotionModel.custom(args.model)]
    except (OSError, ValueError) as e:
        p.error(str(e))

    results = []
    for model in models:
        t0 = time.time()
        preds = predict_all(model, x)
        res = score(y_true, preds)
        res["model"] = model.name
        res["seconds"] = time.time() - t0
        results.append(res)
        print(f"  {model.name}: {res['accuracy']:.1%} accuracy in {res['seconds']:.1f}s")

    table = format_markdown(results, len(y_true))
    print("\n" + table)
    gap = results[0]["accuracy"] - results[1]["accuracy"]
    if abs(gap) < 1e-9:
        print("It's a tie on accuracy!")
    elif gap > 0:
        print(f"{results[0]['model']} is ahead by {gap * 100:.1f} points of accuracy.")
    else:
        print(f"{results[1]['model']} beats {results[0]['model']} by {-gap * 100:.1f} points of accuracy!")

    if args.out:
        out = Path(args.out)
        if str(out.parent) not in ("", "."):
            out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
        print(f"Saved {out}")
    return results


if __name__ == "__main__":
    main()
