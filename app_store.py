"""
app_store.py - the folders, settings and saved-session helpers for the desktop app (app.py).

The desktop app keeps everything you make in ONE folder, saves/ inside the project:

    saves/settings.json             the choices you made in the app
    saves/mood_<date>-<time>.csv    one row per mood sample
    saves/mood_<date>-<time>.html   the session report that goes with it
    saves/emotion_<date>_<time>.png a screenshot from the live view
    saves/photo_<name>_<date>_<time>.png  a photo with the detector drawn on it
    saves/game_scores.json          the best "hold that face" score
    saves/my_emotion_model.onnx     a model you trained in the Train tab (+ .json and .pt)
    saves/comparison.md             the table from the Compare tab

There is no Tkinter in this file, so everything here is easy to test.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from emotion_model import EMOTIONS
from mood_log import SAMPLE_INTERVAL, default_log_path

APP_DIR = Path(__file__).resolve().parent
SAVES_DIR_NAME = "saves"
SETTINGS_FILE = "settings.json"
SCORES_FILE = "game_scores.json"
ERROR_LOG = "error.log"

# The choices the app remembers between runs. Anything missing from settings.json
# (or damaged in it) falls back to these values.
DEFAULTS = {
    "camera": 0,           # webcam number for the Live tab
    "detector": "yunet",   # "yunet" (better) or "haar" (built into OpenCV)
    "min_face": 60,        # smallest face size in pixels
    "model": "",           # "" = pretrained FER+, else the path to a custom .onnx
    "smoothing": 0.7,      # 0 = jumpy labels, 0.95 = very steady
    "mirror": True,        # flip the camera picture like a mirror
    "emoji": False,        # draw a cartoon emoji on each face
    "bars": True,          # draw the 7-emotion bar chart beside each face
    "timeline": True,      # draw the 30-second mood strip while recording
}


# ---------------------------------------------------------------- paths

def default_saves_dir() -> Path:
    """The one folder where the app puts everything it makes."""
    return APP_DIR / SAVES_DIR_NAME


def resolve_user_path(value) -> Path:
    """A path typed by the user: ~ and relative paths are based on the project folder."""
    p = Path(str(value).strip()).expanduser()
    return p if p.is_absolute() else APP_DIR / p


_PATH_LOCK = threading.Lock()
_RESERVED_PATHS: set[str] = set()


def _unique_path(path: Path) -> Path:
    """A name that no existing file and no earlier call in this run has used yet.

    Two saves in the same second (even from two threads, such as a camera log and a video log)
    get _2, _3, ... instead of overwriting each other.
    """
    path = Path(path)
    with _PATH_LOCK:
        cand = path
        n = 2
        while cand.exists() or str(cand) in _RESERVED_PATHS:
            cand = path.with_name(f"{path.stem}_{n}{path.suffix}")
            n += 1
        _RESERVED_PATHS.add(str(cand))
        return cand


def new_mood_log_path(saves_dir=None, now: float | None = None) -> Path:
    """A fresh timestamped CSV path for a new mood log, inside saves/."""
    return _unique_path(default_log_path(Path(saves_dir or default_saves_dir()), now))


def new_screenshot_path(saves_dir=None, now: float | None = None) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return _unique_path(Path(saves_dir or default_saves_dir()) / f"emotion_{stamp}.png")


def new_photo_result_path(photo_path, saves_dir=None, now: float | None = None) -> Path:
    """Where a processed photo is saved: saves/photo_<photo name>_<date>_<time>.png"""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(photo_path).stem).strip("_") or "photo"
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return _unique_path(Path(saves_dir or default_saves_dir()) / f"photo_{stem}_{stamp}.png")


# ---------------------------------------------------------------- settings

def _clean_int(value, default: int, lo: int, hi: int) -> int:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _clean_float(value, default: float, lo: float, hi: float) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return max(lo, min(hi, x))


def clean_settings(raw) -> dict:
    """Return a complete, valid settings dict built from anything (a broken file, old keys, ...)."""
    out = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return out
    out["camera"] = _clean_int(raw.get("camera", DEFAULTS["camera"]), DEFAULTS["camera"], 0, 9)
    out["detector"] = "haar" if str(raw.get("detector", "")).strip().lower() == "haar" else "yunet"
    out["min_face"] = _clean_int(raw.get("min_face", DEFAULTS["min_face"]), DEFAULTS["min_face"], 20, 1000)
    model = raw.get("model", "")
    out["model"] = model.strip() if isinstance(model, str) else ""
    out["smoothing"] = round(_clean_float(raw.get("smoothing", DEFAULTS["smoothing"]),
                                         DEFAULTS["smoothing"], 0.0, 0.95), 3)
    for key in ("mirror", "emoji", "bars", "timeline"):
        value = raw.get(key, DEFAULTS[key])
        out[key] = value if isinstance(value, bool) else DEFAULTS[key]
    return out


def load_settings(saves_dir=None) -> dict:
    """Read saves/settings.json. A missing or damaged file gives the default settings."""
    path = Path(saves_dir or default_saves_dir()) / SETTINGS_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    return clean_settings(raw)


def save_settings(settings: dict, saves_dir=None) -> bool:
    """Write saves/settings.json. Returns True when the file was written."""
    path = Path(saves_dir or default_saves_dir()) / SETTINGS_FILE
    data = clean_settings(settings)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return True
    except OSError:
        return False


def write_error_log(message: str, saves_dir=None) -> None:
    """Add a note to saves/error.log so a crash in the windowless app can be read later."""
    try:
        path = Path(saves_dir or default_saves_dir())
        path.mkdir(parents=True, exist_ok=True)
        with open(path / ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    except OSError:
        pass


# ---------------------------------------------------------------- image files

def read_image(path):
    """Read a photo as BGR, also when the path has letters outside ASCII (common on Windows)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def write_image(path, image_bgr) -> bool:
    """Write a BGR image as PNG/JPG/..., also when the path has letters outside ASCII."""
    path = Path(path)
    suffix = path.suffix.lower() or ".png"
    try:
        ok, buf = cv2.imencode(suffix, image_bgr)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(str(path))
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- saved mood sessions

@dataclass
class FaceInfo:
    track_id: int
    samples: int
    dominant: str
    share: float        # part of this face's samples where its top emotion was dominant (0-1)
    duration: float     # time this face was actually sampled, in seconds


@dataclass
class SessionInfo:
    """What the Mood log tab shows about one saved session (reads the CSV file)."""
    name: str
    csv_path: Path
    html_path: Path
    when: str
    sort_key: float
    samples: int = 0
    faces: list[FaceInfo] = field(default_factory=list)
    duration: float = 0.0
    shares: dict[str, float] = field(default_factory=lambda: {e: 0.0 for e in EMOTIONS})
    dominant: str | None = None

    @property
    def html_ready(self) -> bool:
        return self.html_path.is_file()


_STAMP_RE = re.compile(r"^mood_(\d{8})-(\d{6})(?:_\d+)?$")


def _when_for(csv_path: Path, mtime: float) -> tuple[str, float]:
    """A friendly date for a session: taken from the file name, else from the file time."""
    m = _STAMP_RE.match(csv_path.stem)
    if m:
        try:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return dt.strftime("%d %b %Y, %H:%M"), dt.timestamp()
        except ValueError:
            pass
    return time.strftime("%d %b %Y, %H:%M", time.localtime(mtime)), float(mtime)


def read_session(csv_path, sample_interval: float = SAMPLE_INTERVAL) -> SessionInfo | None:
    """Read one mood CSV and work out the same numbers as the HTML report.

    Returns None when the file is not a mood log or has no samples.
    """
    csv_path = Path(csv_path)
    try:
        mtime = csv_path.stat().st_mtime
        f = open(csv_path, newline="", encoding="utf-8", errors="replace")
    except OSError:
        return None
    rows: list[tuple[float, int, str]] = []
    with f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or [h.strip() for h in header[:4]] != ["time_s", "track_id", "emotion", "confidence"]:
            return None
        for row in reader:
            if len(row) < 3:
                continue
            try:
                t = float(row[0])
                tid = int(row[1])
            except ValueError:
                continue
            emo = row[2].strip()
            if emo not in EMOTIONS:
                continue
            rows.append((t, tid, emo))
    if not rows:
        return None

    n = len(rows)
    shares = {e: sum(1 for r in rows if r[2] == e) / n for e in EMOTIONS}
    dominant = max(EMOTIONS, key=lambda e: shares[e]) if n else None
    times = {round(r[0], 2) for r in rows}
    by_face: dict[int, list[tuple[float, int, str]]] = {}
    for r in rows:
        by_face.setdefault(r[1], []).append(r)
    faces = []
    for tid in sorted(by_face):
        frows = by_face[tid]
        top = max(EMOTIONS, key=lambda e: sum(1 for r in frows if r[2] == e))
        top_count = sum(1 for r in frows if r[2] == top)
        faces.append(FaceInfo(track_id=tid, samples=len(frows), dominant=top,
                              share=top_count / len(frows), duration=len(frows) * sample_interval))
    when, sort_key = _when_for(csv_path, mtime)
    return SessionInfo(
        name=csv_path.stem,
        csv_path=csv_path,
        html_path=csv_path.with_suffix(".html"),
        when=when,
        sort_key=sort_key,
        samples=n,
        faces=faces,
        duration=len(times) * sample_interval,   # the time the log really covers
        shares=shares,
        dominant=dominant,
    )


def list_sessions(saves_dir=None) -> list[SessionInfo]:
    """Every saved mood session in saves/, newest first. Broken files are skipped."""
    folder = Path(saves_dir or default_saves_dir())
    try:
        files = list(folder.glob("mood_*.csv"))
    except OSError:
        return []
    sessions = []
    for path in files:
        info = read_session(path)
        if info is not None:
            sessions.append(info)
    sessions.sort(key=lambda s: (s.sort_key, s.name), reverse=True)
    return sessions


# ---------------------------------------------------------------- open in the OS

def open_path(path) -> bool:
    """Open a file or folder with the computer's normal app (browser for .html, Explorer for folders).

    Returns False when the path is missing or could not be opened.
    """
    p = Path(path)
    if not p.exists():
        return False
    try:
        if sys.platform == "win32":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        try:
            return bool(webbrowser.open(p.resolve().as_uri()))
        except Exception:
            return False
