"""
game.py - the "hold that face" mini game.

The app names an emotion. Make that face and hold it for one second to score.
The faster you match, the more points you get. Keep a streak alive and beat your
best score, which is saved to disk.

Rules:
    * 15 seconds per round, 1 second hold to score.
    * Points = 100 minus 5 for every second used (at least 10).
    * If several faces are in view, the largest face (nearest the camera) plays.
    * The round timer waits while no face is visible.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from emoji_draw import COLORS, draw_emoji
from emotion_model import EMOTIONS

ROUND_TIME = 15.0
HOLD_TIME = 1.0
NEXT_DELAY = 1.2
MAX_STEP = 1.0           # longest time step counted in one update (seconds)
POINTS_BASE = 100
POINTS_PER_SECOND = 5
POINTS_MIN = 10


def load_best(path) -> int:
    """Read the saved best score. A missing or broken file counts as zero."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return max(0, int(data.get("best", 0))) if isinstance(data, dict) else 0
    except (OSError, ValueError, TypeError):
        return 0


def save_best(path, best: int, now: float | None = None) -> bool:
    """Write the best score as JSON. Returns True when it was saved."""
    try:
        p = Path(path)
        if str(p.parent) not in ("", "."):
            p.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))
        p.write_text(json.dumps({"best": int(best), "updated": stamp}, indent=2) + "\n", encoding="utf-8")
        return True
    except OSError:
        return False


def pick_player(tracks):
    """The largest face in view plays. Returns None when no face is visible.

    A track with missing detection on this frame (missed > 0) does not count, so the
    game timer and the timeline wait while nobody is in view.
    """
    visible = [t for t in tracks if getattr(t, "missed", 0) == 0]
    if not visible:
        return None
    return max(visible, key=lambda t: float(t.box[2]) * float(t.box[3]))


def points_for(elapsed: float) -> int:
    """Faster matches score more: 100 minus 5 per whole second used, never less than 10."""
    seconds = int(max(0.0, elapsed) + 1e-6)  # the tiny nudge absorbs float rounding at whole seconds
    return max(POINTS_MIN, POINTS_BASE - POINTS_PER_SECOND * seconds)


def top_emotion(track) -> str:
    return EMOTIONS[int(np.argmax(track.probs))]


class HoldThatFaceGame:
    """Game state. Call start(), update() on every frame, then draw()."""

    def __init__(self, scores_path="game_scores.json", rng=None, clock=time.time):
        self.scores_path = Path(scores_path)
        self.rng = rng or random.Random()
        self.clock = clock
        self.best = load_best(self.scores_path)
        self.active = False
        self.phase = "idle"      # idle | play | win | miss
        self.target: str | None = None
        self.score = 0
        self.streak = 0
        self.rounds_won = 0
        self.rounds_lost = 0
        self.time_left = ROUND_TIME
        self.hold = 0.0
        self.last_points = 0
        self.last_event: str | None = None
        self.beat_best = False
        self._last_update: float | None = None
        self._phase_started: float | None = None

    # ------------------------------------------------ control
    def start(self, now: float | None = None):
        now = self.clock() if now is None else float(now)
        self.active = True
        self.score = self.streak = self.rounds_won = self.rounds_lost = 0
        self.last_points = 0
        self.last_event = None
        self.beat_best = False
        self.target = None
        self._next_round(now)

    def stop(self, now: float | None = None) -> bool:
        """End the game. Returns True if this game set a new best score."""
        bested = self.active and self.beat_best
        self.active = False
        self.phase = "idle"
        self._last_update = None
        if bested:
            save_best(self.scores_path, self.best, now)
        return bested

    def toggle(self, now: float | None = None) -> bool:
        if self.active:
            self.stop(now)
        else:
            self.start(now)
        return self.active

    def _next_round(self, now: float):
        choices = [e for e in EMOTIONS if e != self.target] or list(EMOTIONS)
        self.target = self.rng.choice(choices)
        self.phase = "play"
        self.time_left = ROUND_TIME
        self.hold = 0.0
        self._phase_started = now
        self._last_update = now

    # ------------------------------------------------ play
    def update(self, tracks, now: float | None = None) -> str | None:
        """Advance the game with this frame's tracks. Returns 'win', 'miss' or None."""
        if not self.active or self.phase == "idle":
            return None
        now = self.clock() if now is None else float(now)
        if self._last_update is None:
            self._last_update = now
        dt = min(MAX_STEP, max(0.0, now - self._last_update))
        self._last_update = now

        if self.phase in ("win", "miss"):
            if self._phase_started is not None and now - self._phase_started >= NEXT_DELAY:
                self._next_round(now)
            return None

        player = pick_player(tracks)
        if player is None:
            return None  # no face in view: the round timer waits
        self.time_left = max(0.0, self.time_left - dt)
        if top_emotion(player) == self.target:
            self.hold = min(HOLD_TIME, self.hold + dt)
        else:
            self.hold = max(0.0, self.hold - dt * 2)  # wrong face: the meter drains fast
        if self.hold >= HOLD_TIME - 1e-9:
            elapsed = ROUND_TIME - self.time_left
            self.last_points = points_for(elapsed)
            self.score += self.last_points
            self.streak += 1
            self.rounds_won += 1
            self.last_event = "win"
            self.phase = "win"
            self._phase_started = now
            if self.score > self.best:
                self.best = self.score
                self.beat_best = True
                save_best(self.scores_path, self.best, now)
            return "win"
        if self.time_left <= 0:
            self.time_left = 0.0
            self.hold = 0.0
            self.streak = 0
            self.rounds_lost += 1
            self.last_event = "miss"
            self.phase = "miss"
            self._phase_started = now
            return "miss"
        return None


# ---------------------------------------------------------------- drawing

def _fit_scale(text, font, max_w, scale, thick):
    while scale > 0.3 and cv2.getTextSize(text, font, scale, thick)[0][0] > max_w:
        scale *= 0.9
    return scale


def draw_game(img, game: HoldThatFaceGame, tracks=None):
    """Draw the game panel at the top centre of img. Returns its rectangle or None."""
    if not game.active or game.target is None:
        return None
    H, W = img.shape[:2]
    if W < 220 or H < 120:
        return None
    s = max(0.55, min(1.0, (W - 16) / 560.0, H / 360.0))
    pw, ph = min(int(round(560 * s)), W - 8), int(round(98 * s))
    x0, y0 = (W - pw) // 2, 6
    x1, y1 = x0 + pw, y0 + ph
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.28).astype(img.dtype)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (105, 105, 105), 1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = int(round(12 * s))
    white, dim, green = (245, 245, 245), (185, 185, 185), (90, 220, 90)

    # Row A: title on the left, score line on the right.
    row_a = y0 + int(round(22 * s))
    cv2.putText(img, "HOLD THAT FACE", (x0 + pad, row_a), font, 0.45 * s, dim, 1, cv2.LINE_AA)
    stats = f"Score {game.score}  |  Streak {game.streak}  |  Best {game.best}"
    sc = _fit_scale(stats, font, pw * 0.55, 0.45 * s, 1)
    tw = cv2.getTextSize(stats, font, sc, 1)[0][0]
    cv2.putText(img, stats, (x1 - pad - tw, row_a), font, sc, white, 1, cv2.LINE_AA)

    # Row B: emoji preview and the prompt, with the countdown on the right.
    row_b = y0 + int(round(57 * s))
    emo_r = max(8, int(round(18 * s)))
    draw_emoji(img, x0 + pad + emo_r, y0 + int(round(47 * s)), emo_r, game.target)
    target_color = COLORS.get(game.target, white)
    if game.phase == "win":
        prompt, color = f"+{game.last_points} points! Great face!", green
    elif game.phase == "miss":
        prompt, color = f"Time's up! It was {game.target}.", (90, 150, 255)
    else:
        prompt, color = f"Make a {game.target} face!", target_color
    countdown = "Next..." if game.phase in ("win", "miss") else f"{max(0.0, game.time_left):.0f}s"
    cd_scale = 0.5 * s
    cd_w = cv2.getTextSize(countdown, font, cd_scale, 1)[0][0]
    prompt_x = x0 + pad + 2 * emo_r + int(round(10 * s))
    prompt_max = max(60, x1 - pad - cd_w - int(round(14 * s)) - prompt_x)
    p_scale = _fit_scale(prompt, font, prompt_max, 0.72 * s, 2)
    cv2.putText(img, prompt, (prompt_x, row_b), font, p_scale, color, 2, cv2.LINE_AA)
    cv2.putText(img, countdown, (x1 - pad - cd_w, row_b), font, cd_scale, white, 1, cv2.LINE_AA)

    # Hold meter, then the round timer as a thin bar.
    bx0, bx1 = x0 + pad, x1 - pad
    hy0, hy1 = y0 + int(round(65 * s)), y0 + int(round(77 * s))
    cv2.rectangle(img, (bx0, hy0), (bx1, hy1), (70, 70, 70), -1)
    frac = 1.0 if game.phase == "win" else max(0.0, min(1.0, game.hold / HOLD_TIME))
    if frac > 0:
        cv2.rectangle(img, (bx0, hy0), (bx0 + int((bx1 - bx0) * frac), hy1),
                      green if game.phase == "win" else target_color, -1)
    ty0, ty1 = y0 + int(round(83 * s)), y0 + int(round(88 * s))
    cv2.rectangle(img, (bx0, ty0), (bx1, ty1), (60, 60, 60), -1)
    tfrac = max(0.0, min(1.0, game.time_left / ROUND_TIME))
    cv2.rectangle(img, (bx0, ty0), (bx0 + int((bx1 - bx0) * tfrac), ty1), (220, 220, 220), -1)

    if game.phase == "play" and pick_player(tracks) is None:
        tip = "No face in view - the timer is waiting"
        cv2.putText(img, tip, (x0 + pad, y1 - int(round(3 * s))), font, 0.4 * s, (120, 200, 255), 1, cv2.LINE_AA)
    return x0, y0, x1, y1
