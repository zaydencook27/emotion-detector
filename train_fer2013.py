"""
train_fer2013.py - train your own emotion model on FER-2013 and export it for emotion_cam.py.

FER-2013 is ~35,000 48x48 grayscale faces labelled with the 7 basic emotions.
Get it from Kaggle (https://www.kaggle.com/datasets/msambare/fer2013) - it unpacks to:
    fer2013/train/angry/*.jpg ... fer2013/test/surprise/*.jpg
The original fer2013.csv (columns: emotion, pixels, Usage) works too.

Run (a GPU makes this ~20x faster; Google Colab's free GPU is fine):
    python train_fer2013.py --data fer2013                      # folder layout
    python train_fer2013.py --data fer2013.csv                  # csv layout
    python train_fer2013.py --data fer2013 --arch resnet        # a stronger, slower model
    python train_fer2013.py --data fer2013 --resume my_emotion_model.pt --epochs 10
    python train_fer2013.py --data fer2013 --epochs 2 --batch 8 # quick smoke test

Writes my_emotion_model.onnx + my_emotion_model.json + my_emotion_model.pt. Then:
    python emotion_cam.py --model my_emotion_model.onnx
    python compare_models.py --data fer2013 --model my_emotion_model.onnx
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Re-exported so older code that imports them from here keeps working.
from fer2013_data import CLASS_DIRS, LABELS, SIZE, load_csv, load_folder, load_split  # noqa: F401

ARCHS = ("cnn", "resnet")


# ---------------------------------------------------------------- data

class Faces(Dataset):
    """Holds faces as uint8; does light augmentation on the GPU-friendly tensor side."""

    def __init__(self, x, y, train: bool):
        self.x = torch.from_numpy(x).float().unsqueeze(1)  # (N, 1, 48, 48), values 0-255
        self.y = torch.from_numpy(y).long()
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.train:
            if torch.rand(1) < 0.5:
                img = img.flip(-1)  # mirror
            # small random shift/zoom/rotation, so the model copes with imperfect face crops
            angle = (torch.rand(1) - 0.5) * 0.35          # about +-10 degrees
            scale = 1 + (torch.rand(1) - 0.5) * 0.2        # +-10% zoom
            tx, ty = (torch.rand(2) - 0.5) * 0.16          # +-8% shift
            cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
            theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32).unsqueeze(0)
            grid = F.affine_grid(theta, (1, 1, SIZE, SIZE), align_corners=False)
            img = F.grid_sample(img.unsqueeze(0), grid, padding_mode="border", align_corners=False)[0]
            img = (img * (0.8 + 0.4 * torch.rand(1)) + (torch.rand(1) - 0.5) * 40).clamp(0, 255)  # lighting
        return img, self.y[i]


# ---------------------------------------------------------------- models

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(0.25),
    )


class EmotionCNN(nn.Module):
    """A small VGG-style CNN: 48x48 -> 24 -> 12 -> 6 -> 3, then a classifier.
    Takes raw 0-255 pixels and normalises inside, so the exported ONNX model needs no extra prep."""

    def __init__(self, n_classes=7):
        super().__init__()
        self.features = nn.Sequential(block(1, 64), block(64, 128), block(128, 256), block(256, 512))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(512 * 3 * 3, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = (x / 255.0 - 0.5) / 0.5
        return self.head(self.features(x))


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions plus a shortcut, the building block of a ResNet."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class ResNetEmotion(nn.Module):
    """A compact ResNet for 48x48 faces: four stages (48 -> 24 -> 12 -> 6) and an average pool.
    Like EmotionCNN, it takes raw 0-255 pixels and normalises inside the network."""

    def __init__(self, n_classes=7):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256, 2), ResidualBlock(256, 256))
        self.layer4 = nn.Sequential(ResidualBlock(256, 512, 2), ResidualBlock(512, 512))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = (x / 255.0 - 0.5) / 0.5
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(x)


def make_model(arch: str = "cnn", n_classes: int = len(LABELS)) -> nn.Module:
    """Build a fresh, untrained model: 'cnn' (small VGG-style) or 'resnet' (stronger, slower)."""
    if arch == "cnn":
        return EmotionCNN(n_classes)
    if arch == "resnet":
        return ResNetEmotion(n_classes)
    raise ValueError(f"Unknown model type {arch!r}; choose one of: {', '.join(ARCHS)}")


# ---------------------------------------------------------------- train / evaluate

def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            # average the prediction for the face and its mirror image ("test-time augmentation")
            logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return correct / total if total else 0.0


# ---------------------------------------------------------------- export / checkpoints

def export_kwargs(export_fn) -> dict:
    """Keyword arguments for torch.onnx.export that work on both old and new PyTorch.

    PyTorch 2.4+ has a `dynamo` switch (new exporter), and newer versions turn it on
    by default. We pass dynamo=False when the function knows that argument, so we keep
    the classic TorchScript exporter that needs no extra packages. PyTorch 2.2 and 2.3
    do not have the argument, so we leave it out there.
    """
    kw = dict(input_names=["face"], output_names=["logits"])
    if "dynamo" in inspect.signature(export_fn).parameters:
        kw["dynamo"] = False
    return kw


def export_onnx(model: nn.Module, out_path, arch: str = "cnn",
                labels=LABELS, input_size: int = SIZE) -> Path:
    """Save the model as ONNX plus a small .json with its labels. Returns the .json path."""
    out_path = Path(out_path)
    if str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval().to("cpu")
    dummy = torch.zeros(1, 1, input_size, input_size)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs(torch.onnx.export))
    meta = out_path.with_suffix(".json")
    meta.write_text(json.dumps({"labels": list(labels), "input_size": int(input_size), "arch": arch}, indent=2) + "\n",
                    encoding="utf-8")
    return meta


def save_checkpoint(path, state: dict, arch: str, epoch: int, best: float):
    """Write the best weights and a few details so training can continue later."""
    path = Path(path)
    if str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "arch": arch, "labels": list(LABELS), "epoch": int(epoch), "best": float(best)}, path)


def load_checkpoint(path, device="cpu") -> dict:
    """Load a .pt file saved by this script (or a bare state_dict from older versions)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}")
    data = torch.load(path, map_location=device)
    if isinstance(data, dict) and "model" in data:
        return data
    return {"model": data, "arch": "cnn", "best": 0.0, "epoch": 0}


def _clone_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description="Train an emotion model on FER-2013 and export it to ONNX.")
    p.add_argument("--data", required=True, help="fer2013 folder (with train/ and test/) or fer2013.csv")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="my_emotion_model.onnx")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--arch", choices=ARCHS, default=None,
                   help="cnn = small VGG-style net (default), resnet = residual net (stronger, slower)")
    p.add_argument("--resume", metavar="CHECKPOINT", help="continue training from a .pt file saved by an earlier run")
    p.add_argument("--early-stop", type=int, default=0, metavar="N",
                   help="stop if N epochs pass with no better test accuracy (0 = off, default)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--history", metavar="FILE.csv", help="save one CSV row per epoch (loss, test accuracy, time)")
    args = p.parse_args(argv)

    if args.epochs < 1:
        p.error("--epochs must be at least 1")
    if args.batch < 1:
        p.error("--batch must be at least 1")
    if args.workers < 0:
        p.error("--workers cannot be negative")
    if args.early_stop < 0:
        p.error("--early-stop cannot be negative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    resume = load_checkpoint(Path(args.resume)) if args.resume else None
    arch = args.arch or (resume.get("arch", "cnn") if resume else "cnn")
    if arch not in ARCHS:
        where = f" in {args.resume}" if args.resume else ""
        raise SystemExit(f"Unknown model type {arch!r}{where}. Choose one of: {', '.join(ARCHS)}")

    mps = getattr(torch.backends, "mps", None)
    device = "cuda" if torch.cuda.is_available() else "mps" if mps is not None and mps.is_available() else "cpu"
    print(f"Training on {device}")

    xtr, ytr = load_split(Path(args.data), "train")
    xte, yte = load_split(Path(args.data), "test")
    print(f"{len(ytr)} training faces, {len(yte)} test faces")

    train_set = Faces(xtr, ytr, True)
    train_dl = DataLoader(train_set, args.batch, shuffle=True, num_workers=args.workers,
                          drop_last=len(train_set) >= args.batch)
    test_dl = DataLoader(Faces(xte, yte, False), 256, num_workers=args.workers)

    model = make_model(arch, len(LABELS)).to(device)
    print(f"Model: {arch} ({sum(prm.numel() for prm in model.parameters()):,} weights)")

    best, best_epoch, best_state = 0.0, 0, None
    if resume:
        try:
            model.load_state_dict(resume["model"])
        except RuntimeError as e:
            raise SystemExit(f"Couldn't load {args.resume} into the {arch} model. "
                             f"Use the matching --arch, or start a new run without --resume. ({e})")
        best = float(resume.get("best", 0.0))
        best_epoch = int(resume.get("epoch", 0))
        best_state = _clone_state(model)
        print(f"Resumed from {args.resume}: best test accuracy so far {best:.1%}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=args.epochs * len(train_dl))
    # "disgust" has very few examples, so weight classes by how rare they are (gently, via sqrt).
    counts = np.bincount(ytr, minlength=len(LABELS)).astype(np.float32)
    weights = torch.tensor(np.sqrt(counts.max() / np.maximum(counts, 1)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    ckpt_path = Path(args.out).with_suffix(".pt")
    hist_file, hist_writer = None, None
    if args.history:
        hist_path = Path(args.history)
        if str(hist_path.parent) not in ("", "."):
            hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_file = open(hist_path, "w", newline="", encoding="utf-8")
        hist_writer = csv.writer(hist_file)
        hist_writer.writerow(["epoch", "loss", "test_acc", "seconds"])

    stale = 0
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, running = time.time(), 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                running += loss.item()
            acc = evaluate(model, test_dl, device)
            loss_avg = running / max(1, len(train_dl))
            flag = ""
            if acc > best:
                best, best_epoch, stale = acc, epoch, 0
                best_state = _clone_state(model)
                save_checkpoint(ckpt_path, best_state, arch, epoch, best)
                flag = "  * best so far, saved"
            else:
                stale += 1
            took = time.time() - t0
            print(f"epoch {epoch:3d}/{args.epochs}  loss {loss_avg:.3f}  test acc {acc:.1%}  ({took:.0f}s){flag}")
            if hist_writer is not None:
                hist_writer.writerow([epoch, f"{loss_avg:.4f}", f"{acc:.4f}", f"{took:.1f}"])
                hist_file.flush()
            if args.early_stop and stale >= args.early_stop:
                print(f"No improvement for {stale} epochs; stopping early.")
                break
    finally:
        if hist_file is not None:
            hist_file.close()

    if best_state is None:
        # Accuracy never rose above zero (tiny or odd data). Keep the last weights anyway.
        best_state = _clone_state(model)
        best_epoch = args.epochs
        best = evaluate(model, test_dl, device)
    if not ckpt_path.exists():
        save_checkpoint(ckpt_path, best_state, arch, best_epoch, best)

    model.load_state_dict(best_state)
    meta_path = export_onnx(model, args.out, arch)
    print(f"\nBest test accuracy {best:.1%}" + (f" (epoch {best_epoch})" if best_epoch else "") +
          f". Wrote {args.out}, {meta_path} and {ckpt_path}")
    print(f"Try it:  python emotion_cam.py --model {args.out}")
    return {"out": str(args.out), "best": best, "arch": arch}


if __name__ == "__main__":
    main()
