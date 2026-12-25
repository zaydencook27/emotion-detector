"""
face_tracker.py - follows faces from frame to frame and smooths their emotions.

Without this, the label on a face jumps around every frame, because each frame
is judged on its own. The tracker matches each new face box to the closest box
from the last frame (by overlap), then blends the new probabilities into a
running average, so a label only changes when the expression really changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def iou(a, b) -> float:
    """Intersection-over-union of two (x, y, w, h) boxes: 0 = apart, 1 = identical."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    id: int
    box: np.ndarray        # smoothed (x, y, w, h)
    probs: np.ndarray      # smoothed emotion probabilities
    missed: int = 0        # frames in a row with no matching detection
    age: int = 1           # frames seen


class FaceTracker:
    def __init__(self, smoothing: float = 0.7, box_smoothing: float = 0.5,
                 min_iou: float = 0.3, max_missed: int = 8):
        """
        smoothing:     0 = no smoothing, closer to 1 = steadier but slower labels.
        box_smoothing: same idea for the box position, so it doesn't jitter.
        min_iou:       how much a new box must overlap an old one to be "the same face".
        max_missed:    frames a face can vanish (a blink, a hand) before we forget it.
        """
        self.smoothing = smoothing
        self.box_smoothing = box_smoothing
        self.min_iou = min_iou
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, boxes, probs_list) -> list[Track]:
        """Feed this frame's face boxes and their raw probabilities; get live tracks back."""
        # Score every (track, detection) pair, then greedily take the best matches.
        pairs = sorted(
            ((iou(t.box, b), ti, di) for ti, t in enumerate(self.tracks) for di, b in enumerate(boxes)),
            reverse=True,
        )
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < self.min_iou:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self.tracks[ti]
            a, ab = self.smoothing, self.box_smoothing
            t.probs = a * t.probs + (1 - a) * probs_list[di]          # exponential moving average
            t.box = ab * t.box + (1 - ab) * np.asarray(boxes[di], float)
            t.missed = 0
            t.age += 1

        # Faces nobody matched: count the miss, and drop them after a while.
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        # Detections nobody matched: new faces.
        for di, b in enumerate(boxes):
            if di not in used_d:
                self.tracks.append(Track(self._next_id, np.asarray(b, float), np.asarray(probs_list[di], float)))
                self._next_id += 1

        return [t for t in self.tracks if t.missed == 0 or t.age > 3]
