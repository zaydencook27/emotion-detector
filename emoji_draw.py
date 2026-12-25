"""
emoji_draw.py - colours, text faces and cartoon emoji stickers for the emotions.

The emoji are drawn with OpenCV shapes. They need no image files, stay sharp at
any size, and work offline.
"""

from __future__ import annotations

import cv2
import numpy as np

# One colour per emotion (OpenCV uses BGR, not RGB).
COLORS = {
    "happy": (0, 215, 255),       # gold
    "sad": (200, 120, 40),        # blue
    "angry": (40, 40, 230),       # red
    "surprised": (230, 90, 230),  # pink
    "fear": (160, 60, 130),       # purple
    "disgust": (60, 170, 60),     # green
    "neutral": (190, 190, 190),   # grey
}

# A little text "face" for labels, because OpenCV's text font has no emoji.
FACES = {"happy": ":D", "sad": ":(", "angry": ">:(", "surprised": ":O",
         "fear": "D:", "disgust": ":S", "neutral": ":|"}

FACE_BGR = (60, 200, 250)   # golden yellow sticker face
INK = (45, 40, 55)          # dark brown for eyes and mouths
TONGUE = (140, 110, 240)    # pink (BGR)


def color_hex(emotion: str) -> str:
    """'happy' -> '#FFD700'. RGB hex for HTML."""
    b, g, r = COLORS[emotion]
    return f"#{r:02X}{g:02X}{b:02X}"


def _pt(cx: int, cy: int, r: int, fx: float, fy: float) -> tuple[int, int]:
    """A point given as fractions of the radius from the emoji centre."""
    return int(round(cx + fx * r)), int(round(cy + fy * r))


def draw_emoji(img, cx, cy, r, emotion: str):
    """Draw one cartoon emoji face with radius r centred at (cx, cy), in place."""
    r = int(r)
    if r < 7 or emotion not in COLORS:
        return
    cx, cy = int(cx), int(cy)
    ring = max(2, int(round(r * 0.11)))
    cv2.circle(img, (cx, cy), r, COLORS[emotion], -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(1, r - ring), FACE_BGR, -1, cv2.LINE_AA)

    s = max(1, int(round(r * 0.085)))         # stroke width for lines
    e = max(1, int(round(r * 0.105)))         # eye radius
    ex, ey = 0.34, -0.16                      # eye columns and row

    def eye(sx, radius=e, dy=0.0):
        cv2.circle(img, _pt(cx, cy, r, sx * ex, ey + dy), radius, INK, -1, cv2.LINE_AA)

    if emotion == "happy":
        # closed, smiling eyes
        for sx in (-1, 1):
            axes = (max(2, int(r * 0.16)), max(2, int(r * 0.13)))
            cv2.ellipse(img, _pt(cx, cy, r, sx * ex, ey + 0.06), axes, 0, 180, 360, INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0, 0.12),
                    (max(3, int(r * 0.44)), max(3, int(r * 0.36))), 0, 0, 180, INK, s, cv2.LINE_AA)
    elif emotion == "sad":
        for sx in (-1, 1):
            eye(sx)
            # brows that lift in the middle
            cv2.line(img, _pt(cx, cy, r, sx * 0.60, -0.34), _pt(cx, cy, r, sx * 0.17, -0.47), INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0, 0.62),
                    (max(3, int(r * 0.40)), max(3, int(r * 0.32))), 0, 180, 360, INK, s, cv2.LINE_AA)
    elif emotion == "angry":
        for sx in (-1, 1):
            eye(sx, dy=0.04)
            # brows pushed down towards the nose
            cv2.line(img, _pt(cx, cy, r, sx * 0.62, -0.50), _pt(cx, cy, r, sx * 0.16, -0.32), INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0, 0.64),
                    (max(3, int(r * 0.38)), max(3, int(r * 0.30))), 0, 180, 360, INK, s, cv2.LINE_AA)
    elif emotion == "surprised":
        for sx in (-1, 1):
            eye(sx, radius=max(e, int(r * 0.12)))
            cv2.ellipse(img, _pt(cx, cy, r, sx * ex, -0.42),
                        (max(2, int(r * 0.15)), max(2, int(r * 0.10))), 0, 180, 360, INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0, 0.40),
                    (max(2, int(r * 0.18)), max(3, int(r * 0.24))), 0, 0, 360, INK, -1, cv2.LINE_AA)
    elif emotion == "fear":
        for sx in (-1, 1):
            eye(sx, radius=max(e, int(r * 0.12)))
            cv2.line(img, _pt(cx, cy, r, sx * 0.60, -0.34), _pt(cx, cy, r, sx * 0.18, -0.46), INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0, 0.42),
                    (max(2, int(r * 0.24)), max(3, int(r * 0.20))), 0, 0, 360, INK, -1, cv2.LINE_AA)
    elif emotion == "disgust":
        for sx in (-1, 1):
            eye(sx, dy=0.03)
            # squinting lids
            cv2.line(img, _pt(cx, cy, r, sx * 0.60, ey - 0.02), _pt(cx, cy, r, sx * 0.14, ey - 0.01), INK, s, cv2.LINE_AA)
        # one brow up, one brow down
        cv2.line(img, _pt(cx, cy, r, -0.60, -0.38), _pt(cx, cy, r, -0.17, -0.30), INK, s, cv2.LINE_AA)
        cv2.line(img, _pt(cx, cy, r, 0.17, -0.48), _pt(cx, cy, r, 0.60, -0.40), INK, s, cv2.LINE_AA)
        # wavy mouth with the tongue out
        pts = np.array([_pt(cx, cy, r, fx, fy) for fx, fy in
                        [(-0.36, 0.40), (-0.18, 0.32), (0.0, 0.40), (0.18, 0.32), (0.36, 0.40)]], np.int32)
        cv2.polylines(img, [pts], False, INK, s, cv2.LINE_AA)
        cv2.ellipse(img, _pt(cx, cy, r, 0.10, 0.47),
                    (max(2, int(r * 0.14)), max(2, int(r * 0.11))), 0, 0, 360, TONGUE, -1, cv2.LINE_AA)
    else:  # neutral
        for sx in (-1, 1):
            eye(sx)
        cv2.line(img, _pt(cx, cy, r, -0.32, 0.36), _pt(cx, cy, r, 0.32, 0.36), INK, s, cv2.LINE_AA)


def draw_emoji_badge(img, box, emotion: str):
    """Stick an emoji on the top-right corner of a face box, kept inside the image.

    Returns the circle's bounding box (x0, y0, x1, y1), or None if not drawn.
    """
    if emotion not in COLORS:
        return None
    H, W = img.shape[:2]
    x, y, w, h = (float(v) for v in box)
    r = int(round(max(12, min(56, min(w, h) * 0.28))))
    r = min(r, W // 2 - 1, H // 2 - 1)
    if r < 7:
        return None
    cx = int(round(x + w - r * 0.9))
    cy = int(round(y + r * 0.9))
    cx = max(r, min(W - r, cx))
    cy = max(r, min(H - r, cy))
    draw_emoji(img, cx, cy, r, emotion)
    return cx - r, cy - r, cx + r, cy + r
