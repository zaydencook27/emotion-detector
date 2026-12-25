"""
emotion_cam.py - live emotion detection from your webcam, in a desktop window.

Run:
    python emotion_cam.py                         # webcam, pretrained FER+ model
    python emotion_cam.py --emoji                 # draw cartoon emoji on each face
    python emotion_cam.py --log logs/mood.csv     # record moods, write an HTML report at the end
    python emotion_cam.py --game --emoji          # play "hold that face"
    python emotion_cam.py --model my_model.onnx   # use a model you trained
    python emotion_cam.py --image photo.jpg       # try it on a photo
    python emotion_cam.py --video clip.mp4        # or on a video file

Keys in the window:
    q / Esc  quit              s  save a screenshot       h  show this help
    b        bar charts        e  emoji on each face      m  mirror on/off
    t        mood timeline     l  start/stop mood log     +/-  more/less smoothing
    g        start/stop the "hold that face" game
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from emoji_draw import COLORS, FACES, draw_emoji_badge
from emotion_model import EMOTIONS, EmotionModel
from face_tracker import FaceTracker
from game import HoldThatFaceGame, draw_game, pick_player
from mood_log import MoodLog, default_log_path, draw_timeline, resolve_log_path

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"

HELP_LINES = [
    ("q / Esc", "quit"), ("s", "save a screenshot"), ("b", "bar charts"),
    ("e", "emoji on each face"), ("t", "mood timeline"), ("l", "start/stop mood log"),
    ("g", "hold-that-face game"), ("m", "mirror on/off"), ("+ / -", "more/less smoothing"),
    ("h", "hide this help"),
]


def make_detector(kind: str, min_face: int):
    """YuNet (a small neural net) handles tilted heads and bad light much better than Haar.
    If it can't be downloaded, fall back to the Haar cascade that ships with OpenCV."""
    if kind == "yunet":
        try:
            return YuNetDetector(min_face)
        except Exception as e:
            print(f"YuNet face detector unavailable ({e}); falling back to Haar cascade.")
    return HaarDetector(min_face)


class YuNetDetector:
    def __init__(self, min_face: int = 60, threshold: float = 0.8):
        if not (YUNET_PATH.exists() and YUNET_PATH.stat().st_size > 100_000):
            import urllib.request
            YUNET_PATH.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading YuNet face detector from {YUNET_URL} ...")
            urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
            if YUNET_PATH.stat().st_size < 100_000:
                YUNET_PATH.unlink()
                raise RuntimeError("download failed")
        self.net = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), threshold, 0.3, 5000)
        self.min_face = min_face
        self.size = None

    def detect(self, frame_bgr: np.ndarray, gray: np.ndarray):
        h, w = frame_bgr.shape[:2]
        if self.size != (w, h):
            self.net.setInputSize((w, h))
            self.size = (w, h)
        _, faces = self.net.detect(frame_bgr)
        if faces is None:
            return []
        boxes = []
        for f in faces:
            x, y, bw, bh = (int(v) for v in f[:4])
            if min(bw, bh) >= self.min_face:
                boxes.append((max(0, x), max(0, y), bw, bh))
        return boxes


class HaarDetector:
    """Finds faces with OpenCV's built-in Haar cascade. No download needed (OpenCV 4.x)."""

    def __init__(self, min_face: int = 60):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        self.min_face = min_face

    def detect(self, frame_bgr: np.ndarray, gray: np.ndarray):
        # Detect on a half-size copy for speed, then scale the boxes back up.
        scale = 0.5 if gray.shape[1] > 640 else 1.0
        small = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1.0 else gray
        small = cv2.equalizeHist(small)  # helps in dim or uneven light
        faces = self.cascade.detectMultiScale(
            small, scaleFactor=1.1, minNeighbors=6,
            minSize=(int(self.min_face * scale), int(self.min_face * scale)),
        )
        return [tuple(int(v / scale) for v in f) for f in faces]


def crop_face(gray: np.ndarray, box, pad: float = 0.1) -> np.ndarray:
    """Crop a face with a little margin, like the faces the models were trained on."""
    x, y, w, h = (int(v) for v in box)
    px, py = int(w * pad), int(h * pad)
    H, W = gray.shape
    return gray[max(0, y - py):min(H, y + h + py), max(0, x - px):min(W, x + w + px)]


# ---------------------------------------------------------------- drawing

def _label_layout(text, org, frame_w: int, frame_h: int, scale: float = 0.7, thick: int = 2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    while tw + 10 > frame_w and scale > 0.25:  # a long label on a narrow frame: shrink it to fit
        scale = max(0.25, scale * 0.9)
        (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    w, h = tw + 10, th + base + 6
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, max(0, frame_w - w)))
    y = max(h, min(y, frame_h))
    return x, y - h, min(frame_w, x + w), y, scale, base


def label_rect(text, org, frame_w: int, frame_h: int, scale: float = 0.7, thick: int = 2):
    """Where the label box goes: above org, moved (and shrunk if needed) to stay inside the frame."""
    return _label_layout(text, org, frame_w, frame_h, scale, thick)[:4]


def draw_label(img, text, org, color, scale=0.7, thick=2):
    H, W = img.shape[:2]
    x0, y0, x1, y1, scale, base = _label_layout(text, org, W, H, scale, thick)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    cv2.putText(img, text, (x0 + 5, y1 - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick, cv2.LINE_AA)


MIN_ROW_H = 9


def _bars_layout(frame_w: int, frame_h: int, n: int = len(EMOTIONS), width: int = 160,
                 row_h: int = 18, label_w: int = 78, pad: int = 4):
    """Work out a bar-panel layout that fits fully inside this frame. None if too small."""
    if n <= 0 or frame_w < 64 or frame_h < 64:
        return None
    k = min(1.0, (frame_w - 2 * pad) / (label_w + width + pad), (frame_h - 2 * pad) / (row_h * n + pad))
    if k <= 0:
        return None
    s_row_h = int(round(row_h * k))
    if s_row_h < MIN_ROW_H:
        s_row_h = MIN_ROW_H
        if s_row_h * n + min(pad, 2) > frame_h:
            return None
        k = MIN_ROW_H / row_h  # rows stay readable at this minimum; text follows the rows
    s_pad = max(2, int(round(pad * k)))
    s_label_w = max(20, int(round(label_w * k)))
    s_bar_w = int(round(width * k))
    if s_label_w + s_bar_w + s_pad > frame_w:  # the frame is narrow: shorten the bars
        s_label_w = min(s_label_w, max(20, frame_w // 3))
        s_bar_w = frame_w - s_label_w - s_pad
    if s_bar_w < 6 or s_row_h * n + s_pad > frame_h or s_label_w + s_bar_w + s_pad > frame_w:
        return None
    font_scale = 0.42 * (s_row_h / row_h)
    longest = max(cv2.getTextSize(e, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for e in EMOTIONS)
    if longest > s_label_w - 4:
        font_scale = max(0.25, font_scale * (s_label_w - 4) / longest)
    return {"label_w": s_label_w, "bar_w": s_bar_w, "row_h": s_row_h, "pad": s_pad,
            "font_scale": font_scale, "panel_w": s_label_w + s_bar_w + s_pad,
            "panel_h": s_row_h * n + s_pad}


def bar_panel_size(frame_w: int, frame_h: int, **kw):
    m = _bars_layout(frame_w, frame_h, **kw)
    return None if m is None else (m["panel_w"], m["panel_h"])


def bar_panel_rect(frame_w: int, frame_h: int, x, y, **kw):
    """The panel rectangle for a wanted top-left (x, y), moved so it stays inside the frame."""
    m = _bars_layout(frame_w, frame_h, **kw)
    if m is None:
        return None
    px = int(round(min(max(x, 0), frame_w - m["panel_w"])))
    py = int(round(min(max(y, 0), frame_h - m["panel_h"])))
    return px, py, px + m["panel_w"], py + m["panel_h"]


def draw_bars(img, probs, x, y, width: int = 160, row_h: int = 18):
    """Small bar chart of all 7 emotions for one face, on a see-through dark panel.

    The whole chart always stays inside the frame. Returns its rectangle (x0, y0, x1, y1),
    or None when the frame is too small for a readable chart.
    """
    H, W = img.shape[:2]
    rect = bar_panel_rect(W, H, x, y, width=width, row_h=row_h)
    if rect is None:
        return None
    m = _bars_layout(W, H, width=width, row_h=row_h)
    px, py, px1, py1 = rect
    img[py:py1, px:px1] = (img[py:py1, px:px1] * 0.4).astype(img.dtype)
    rh, lw, bw, pad, fs = m["row_h"], m["label_w"], m["bar_w"], m["pad"], m["font_scale"]
    bx = px + lw
    for i, emo in enumerate(EMOTIONS):
        top = py + pad // 2 + i * rh
        bar_top = top + max(1, int(round(rh * 0.12)))
        bar_bot = top + rh - max(2, int(round(rh * 0.2)))
        if bar_bot <= bar_top:
            bar_bot = bar_top + max(1, rh // 3)
        cv2.putText(img, emo, (px + 4, int(round(top + rh * 0.67))),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (bx, bar_top), (bx + bw - 1, bar_bot), (60, 60, 60), -1)
        p = float(np.clip(probs[i] if i < len(probs) else 0.0, 0.0, 1.0))
        fill_w = min(bw, int(round(bw * p)))
        if fill_w > 0:
            cv2.rectangle(img, (bx, bar_top), (bx + fill_w - 1, bar_bot), COLORS[emo], -1)
    return rect


def _place_bars(frame, probs, x, y, w, h, label_top=None):
    """Put the chart right of the face, else left, else below, else above the label, else clamped."""
    H, W = frame.shape[:2]
    size = bar_panel_size(W, H)
    if size is None:
        return None
    pw, ph = size
    margin = 6
    candidates = [(x + w + 10, y), (x - pw - 10, y), (x, y + h + 8)]
    if label_top is not None:
        candidates.append((x, label_top - ph - 8))  # above the label, so the chart never hides it
    for cx, cy in candidates:
        if cx >= margin and cy >= margin and cx + pw <= W - margin and cy + ph <= H - margin:
            return draw_bars(frame, probs, cx, cy)
    return draw_bars(frame, probs, x, y + h + 8)  # clamped inside the frame


def annotate(frame, tracks, show_bars: bool, show_emoji: bool = False):
    H, W = frame.shape[:2]
    for t in tracks:
        x, y, w, h = (int(v) for v in t.box)
        best = int(np.argmax(t.probs))
        emo, conf = EMOTIONS[best], float(t.probs[best])
        color = COLORS[emo]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        if show_emoji:
            draw_emoji_badge(frame, (x, y, w, h), emo)
        text = f"{FACES[emo]} {emo} {conf:.0%}"
        org = (x, max(30, y))
        label_top = label_rect(text, org, W, H)[1]
        draw_label(frame, text, org, color)
        if show_bars:
            _place_bars(frame, t.probs, x, y, w, h, label_top=label_top)


def draw_help(img, top: int = 10):
    """Draw the key list near the top-left corner (below `top`). Returns its rectangle or None."""
    H, W = img.shape[:2]
    if W < 240 or H < 160:
        return None
    s = max(0.55, min(1.0, (W - 20) / 360.0, (H - 20) / 250.0))
    lh = int(round(20 * s))
    pw, ph = int(round(330 * s)), int(round((len(HELP_LINES) * 20 + 18) * s))
    x0, y0 = 10, max(0, min(int(top), H - ph))
    img[y0:y0 + ph, x0:x0 + pw] = (img[y0:y0 + ph, x0:x0 + pw] * 0.3).astype(img.dtype)
    cv2.rectangle(img, (x0, y0), (x0 + pw - 1, y0 + ph - 1), (100, 100, 100), 1, cv2.LINE_AA)
    for i, (key, what) in enumerate(HELP_LINES):
        yy = y0 + int(round(20 * s)) + i * lh
        cv2.putText(img, key, (x0 + int(10 * s), yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(img, what, (x0 + int(110 * s), yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * s, (240, 240, 240), 1, cv2.LINE_AA)
    return x0, y0, x0 + pw, y0 + ph


def process(frame, detector, model, tracker, show_bars, show_emoji: bool = False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detector.detect(frame, gray)
    kept, probs = [], []
    for b in boxes:
        face = crop_face(gray, b)
        if face.size == 0:
            continue  # box lies outside the frame, so there is nothing to classify
        kept.append(b)
        probs.append(model.predict(face))
    tracks = tracker.update(kept, probs)
    annotate(frame, tracks, show_bars, show_emoji)
    return tracks


def run_image(path, detector, model, show_bars, out_path=None, show_emoji: bool = False):
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"Couldn't read image {path}")
    tracker = FaceTracker(smoothing=0.0)  # one frame, nothing to smooth
    tracks = process(frame, detector, model, tracker, show_bars, show_emoji)
    for t in tracks:
        ranked = sorted(zip(EMOTIONS, t.probs), key=lambda kv: -kv[1])
        print(f"face at {tuple(int(v) for v in t.box)}: " + ", ".join(f"{e} {p:.0%}" for e, p in ranked[:3]))
    if not tracks:
        print("No faces found.")
    if out_path:
        if not cv2.imwrite(str(out_path), frame):
            raise SystemExit(f"Couldn't write {out_path}")
        print(f"Saved {out_path}")
    else:
        try:
            cv2.imshow("Emotion detector", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as e:
            last_line = str(e).strip().splitlines()[-1] if str(e).strip() else str(e)
            raise SystemExit("Couldn't open a window to show the image. "
                             f"Use --out result.png to save it instead. ({last_line})")
    return tracks


def fit_text_scale(text, max_w: int, scale: float = 0.5, thick: int = 1, min_scale: float = 0.25) -> float:
    """Shrink a text scale until the line fits in max_w pixels (never below min_scale)."""
    while scale > min_scale and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > max_w:
        scale = max(min_scale, scale * 0.9)
    return scale


def _save_mood(log: MoodLog) -> bool:
    """Save the mood log, print where it went, and never crash the app over a disk error."""
    try:
        saved = log.save()
    except OSError as e:
        print(f"Couldn't write the mood log: {e}")
        return False
    if saved:
        print(f"Saved mood log: {saved[0]} and report: {saved[1]}")
        return True
    return False


def run_stream(source, detector, model, args):
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(
            f"Couldn't open video source {source!r}. If it's a webcam, try --camera 1, "
            "and on macOS allow camera access for your terminal in System Settings > Privacy."
        )

    tracker = FaceTracker(smoothing=args.smoothing)
    mirror = isinstance(source, int)
    show_bars = not args.no_bars
    show_emoji = bool(getattr(args, "emoji", False))
    show_help = False
    log_arg = getattr(args, "log", None)
    log = MoodLog(resolve_log_path(log_arg)) if log_arg else None
    logging_on = log is not None
    show_timeline = log is not None
    scores_path = getattr(args, "scores", "game_scores.json")
    game = HoldThatFaceGame(scores_path) if getattr(args, "game", False) else None
    if game is not None:
        game.start()
        print(f"Hold-that-face game started! Best score: {game.best}")
    fps, last = 0.0, time.time()
    window = "Emotion detector  (h for help, q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def stop_log():
        nonlocal logging_on
        logging_on = False
        if log is None:
            return
        if log.samples:
            _save_mood(log)
        else:
            log.reset()  # start again from time 0 next time logging is turned on
            print("Nothing was recorded, so no mood log was written.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)  # feels like a mirror, so your left is on the left

            tracks = process(frame, detector, model, tracker, show_bars, show_emoji)
            now = time.time()
            if logging_on and log is not None:
                log.log(tracks, now)
            if game is not None and game.active:
                event = game.update(tracks, now)
                if event == "win":
                    print(f"  +{game.last_points} points! Score {game.score}, streak {game.streak}")
                elif event == "miss":
                    print(f"  Time's up! It was {game.target}.")

            focus = pick_player(tracks)  # largest face that is visible right now
            if show_timeline and log is not None and log.samples:
                draw_timeline(frame, log.samples, log.elapsed(now), track_id=focus.id if focus else None)
            game_rect = None
            if game is not None and game.active:
                game_rect = draw_game(frame, game, tracks)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            hud = f"{model.name} | faces: {len(tracks)} | {fps:4.1f} fps | smoothing {tracker.smoothing:.2f}"
            if logging_on:
                hud += " | REC"
            hud_scale = fit_text_scale(hud, frame.shape[1] - 20)
            cv2.putText(frame, hud, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, hud_scale,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if show_help:
                draw_help(frame, top=(game_rect[3] + 6) if game_rect else 10)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                name = f"emotion_{time.strftime('%Y%m%d_%H%M%S')}.png"
                if cv2.imwrite(name, frame):
                    print(f"Saved {name}")
            elif key == ord("b"):
                show_bars = not show_bars
            elif key == ord("e"):
                show_emoji = not show_emoji
            elif key == ord("t"):
                show_timeline = not show_timeline
            elif key == ord("h"):
                show_help = not show_help
            elif key == ord("l"):
                if logging_on:
                    stop_log()
                else:
                    if log is None:
                        log = MoodLog(default_log_path())
                    logging_on = True
                    show_timeline = True
                    print(f"Recording mood to {log.csv_path} (press l again to save and stop)")
            elif key == ord("g"):
                if game is None:
                    game = HoldThatFaceGame(scores_path)
                if game.active:
                    bested = game.stop(now)
                    print(f"Game stopped. Score {game.score}, best {game.best}." + (" New best!" if bested else ""))
                else:
                    game.start(now)
                    print(f"Hold-that-face game started! Best score: {game.best}")
            elif key == ord("m"):
                mirror = not mirror
            elif key in (ord("+"), ord("=")):
                tracker.smoothing = min(0.95, tracker.smoothing + 0.05)
            elif key in (ord("-"), ord("_")):
                tracker.smoothing = max(0.0, tracker.smoothing - 0.05)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
    finally:
        if log is not None and log.samples:
            _save_mood(log)
        if game is not None and game.active:
            bested = game.stop()
            print(f"Game over. Score {game.score}, best {game.best}." + (" New best!" if bested else ""))
        cap.release()
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(description="Live emotion detection from a webcam, photo or video.")
    p.add_argument("--model", help="path to your own .onnx from train_fer2013.py (default: pretrained FER+)")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--image", help="run on one image instead of the webcam")
    p.add_argument("--video", help="run on a video file instead of the webcam")
    p.add_argument("--out", help="with --image: save the result here instead of opening a window")
    p.add_argument("--smoothing", type=float, default=0.7, help="0 = jumpy, 0.9 = very steady (default 0.7)")
    p.add_argument("--min-face", type=int, default=60, help="smallest face size in pixels (default 60)")
    p.add_argument("--detector", choices=["yunet", "haar"], default="yunet",
                   help="face detector: yunet (better, downloads 230 KB once) or haar (built in)")
    p.add_argument("--no-bars", action="store_true", help="hide the per-face bar chart")
    p.add_argument("--emoji", action="store_true", help="draw a cartoon emoji on each face (key: e)")
    p.add_argument("--log", metavar="FILE_OR_DIR",
                   help="record moods to a .csv and write an .html report beside it (key: l)")
    p.add_argument("--game", action="store_true", help="start in the hold-that-face game (key: g)")
    p.add_argument("--scores", default="game_scores.json",
                   help="where the game keeps your best score (default: game_scores.json)")
    args = p.parse_args(argv)

    if args.image and args.video:
        p.error("use either --image or --video, not both")
    if args.out and not args.image:
        p.error("--out works with --image only; the webcam and videos show a window")
    if not 0.0 <= args.smoothing <= 1.0:
        p.error("--smoothing must be between 0 and 1")
    if args.min_face < 1:
        p.error("--min-face must be at least 1")
    if args.image and args.log:
        p.error("--log works with the webcam or --video, not --image")
    if args.image and args.game:
        p.error("--game works with the webcam or --video, not --image")

    try:
        model = EmotionModel.custom(args.model) if args.model else EmotionModel.pretrained()
    except (OSError, ValueError) as e:
        p.error(str(e))
    detector = make_detector(args.detector, args.min_face)
    print(f"Using model: {model.name}")

    if args.image:
        run_image(Path(args.image), detector, model, not args.no_bars, args.out, args.emoji)
    else:
        run_stream(args.video if args.video else args.camera, detector, model, args)


if __name__ == "__main__":
    main()
