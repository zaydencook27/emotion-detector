import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from emotion_model import EMOTIONS
from face_tracker import Track
from game import (HOLD_TIME, NEXT_DELAY, ROUND_TIME, HoldThatFaceGame, draw_game, load_best, pick_player,
                  points_for, save_best)


def probs_of(emotion, top=0.9):
    p = np.full(len(EMOTIONS), (1 - top) / (len(EMOTIONS) - 1))
    p[EMOTIONS.index(emotion)] = top
    return p


def face(emotion, box=(100, 100, 120, 120), track_id=1):
    return Track(track_id, np.array(box, float), probs_of(emotion))


class ScoreFileTests(unittest.TestCase):
    def test_missing_file_is_zero(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(load_best(Path(d) / "nope.json"), 0)

    def test_broken_file_is_zero(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "scores.json"
            p.write_text("{not json")
            self.assertEqual(load_best(p), 0)
            p.write_text(json.dumps([1, 2, 3]))
            self.assertEqual(load_best(p), 0)

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nested" / "scores.json"
            self.assertTrue(save_best(p, 250, now=1_700_000_000))
            self.assertEqual(load_best(p), 250)
            data = json.loads(p.read_text())
            self.assertEqual(data["best"], 250)
            self.assertIn("updated", data)

    def test_points_formula(self):
        self.assertEqual(points_for(0.0), 100)
        self.assertEqual(points_for(1.0), 95)
        self.assertEqual(points_for(1.99), 95)
        self.assertEqual(points_for(5.0), 75)
        self.assertEqual(points_for(18.0), 10)
        self.assertEqual(points_for(30.0), 10)  # never below 10
        self.assertEqual(points_for(-3.0), 100)

    def test_pick_player_uses_the_largest_face(self):
        self.assertIsNone(pick_player([]))
        small = face("happy", box=(0, 0, 50, 50), track_id=1)
        big = face("sad", box=(0, 0, 200, 100), track_id=2)
        self.assertIs(pick_player([small, big]), big)

    def test_pick_player_ignores_a_face_that_just_left_view(self):
        gone = face("happy", box=(0, 0, 300, 300), track_id=1)
        gone.missed = 2
        live = face("sad", box=(0, 0, 60, 60), track_id=2)
        self.assertIs(pick_player([gone, live]), live)
        self.assertIsNone(pick_player([gone]))

    def test_missing_face_does_not_fill_the_hold_meter(self):
        with tempfile.TemporaryDirectory() as d:
            g = HoldThatFaceGame(Path(d) / "s.json", rng=random.Random(1))
            g.start(now=0.0)
            g.target = "happy"
            gone = face("happy")
            gone.missed = 3
            t = 0.0
            for _ in range(20):
                t += 0.1
                self.assertIsNone(g.update([gone], now=t))
            self.assertEqual(g.hold, 0.0)
            self.assertEqual(g.time_left, ROUND_TIME)
            self.assertEqual(g.phase, "play")


class GameFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scores = Path(self.tmp.name) / "scores.json"

    def new_game(self):
        g = HoldThatFaceGame(self.scores, rng=random.Random(1))
        g.start(now=0.0)
        return g

    def test_start(self):
        g = self.new_game()
        self.assertTrue(g.active)
        self.assertEqual(g.phase, "play")
        self.assertIn(g.target, EMOTIONS)
        self.assertEqual(g.time_left, ROUND_TIME)
        self.assertEqual(g.score, 0)

    def test_matching_face_wins_and_saves_best(self):
        g = self.new_game()
        g.target = "happy"
        tracks = [face("happy")]
        events = []
        for i in range(1, 15):
            ev = g.update(tracks, now=i * 0.1)
            events.append(ev)
            if ev == "win":
                win_at = i * 0.1
                break
        self.assertEqual(events[-1], "win")
        self.assertNotIn("win", events[:-1])
        self.assertAlmostEqual(win_at, HOLD_TIME, places=6)
        self.assertEqual(g.last_points, 95)  # 100 - 5 * 1 second
        self.assertEqual(g.score, 95)
        self.assertEqual(g.streak, 1)
        self.assertEqual(g.rounds_won, 1)
        self.assertEqual(g.phase, "win")
        self.assertEqual(g.best, 95)
        self.assertEqual(load_best(self.scores), 95)

    def test_new_round_after_win_has_a_different_target(self):
        g = self.new_game()
        g.target = "happy"
        g.update([face("happy")], now=1.0)  # one big step is capped at 1.0 s -> win
        self.assertEqual(g.phase, "win")
        g.update([face("happy")], now=1.0 + NEXT_DELAY)  # celebration over
        self.assertEqual(g.phase, "play")
        self.assertNotEqual(g.target, "happy")
        self.assertEqual(g.time_left, ROUND_TIME)
        self.assertEqual(g.hold, 0.0)
        self.assertEqual(g.score, 95)  # no points lost

    def test_wrong_face_drains_the_hold_meter(self):
        g = self.new_game()
        g.target = "happy"
        t = 0.0
        for _ in range(5):
            t += 0.1
            self.assertIsNone(g.update([face("happy")], now=t))
        self.assertAlmostEqual(g.hold, 0.5, places=6)
        for expected in (0.3, 0.1, 0.0):
            t += 0.1
            self.assertIsNone(g.update([face("angry")], now=t))
            self.assertAlmostEqual(g.hold, expected, places=6)
        self.assertEqual(g.phase, "play")

    def test_no_face_pauses_the_timer(self):
        g = self.new_game()
        g.target = "happy"
        for i in range(1, 40):
            self.assertIsNone(g.update([], now=i * 0.5))
        self.assertEqual(g.time_left, ROUND_TIME)
        self.assertEqual(g.phase, "play")

    def test_timeout_resets_streak(self):
        g = self.new_game()
        g.target = "happy"
        g.streak = 3
        event = None
        t = 0.0
        while t < 20 and event is None:
            t += 0.25
            event = g.update([face("angry")], now=t)
        self.assertEqual(event, "miss")
        self.assertEqual(g.phase, "miss")
        self.assertEqual(g.streak, 0)
        self.assertEqual(g.rounds_lost, 1)
        self.assertEqual(g.time_left, 0.0)
        self.assertEqual(g.score, 0)
        g.update([face("angry")], now=t + NEXT_DELAY + 0.01)
        self.assertEqual(g.phase, "play")
        self.assertEqual(g.time_left, ROUND_TIME)
        self.assertNotEqual(g.target, "happy")

    def test_streak_and_total_score_grow(self):
        g = self.new_game()
        g.target = "happy"
        g.update([face("happy")], now=1.0)
        self.assertEqual(g.score, 95)
        g.update([face("happy")], now=1.0 + NEXT_DELAY)
        g.target = "sad"
        t = 1.0 + NEXT_DELAY
        event = None
        while event is None:
            t += 0.1
            event = g.update([face("sad")], now=t)
        self.assertEqual(event, "win")
        self.assertEqual(g.streak, 2)
        self.assertEqual(g.rounds_won, 2)
        self.assertGreater(g.score, 180)
        self.assertEqual(load_best(self.scores), g.score)

    def test_stop_and_toggle(self):
        g = self.new_game()
        g.target = "happy"
        g.update([face("happy")], now=1.0)
        self.assertTrue(g.stop())
        self.assertFalse(g.active)
        self.assertEqual(g.phase, "idle")
        self.assertIsNone(g.update([face("happy")], now=5.0))
        again = HoldThatFaceGame(self.scores, rng=random.Random(2))
        self.assertEqual(again.best, 95)  # loaded from disk
        self.assertTrue(again.toggle(now=0.0))
        self.assertTrue(again.active)
        again.score = 10  # lower than best: stopping must not lower the saved best
        self.assertFalse(again.stop())
        self.assertEqual(load_best(self.scores), 95)


class GameDrawTests(unittest.TestCase):
    def make_game(self, phase="play"):
        g = HoldThatFaceGame("unused_scores.json", rng=random.Random(3))
        g.start(now=0.0)
        g.target = "surprised"
        if phase == "win":
            g.phase, g.last_points, g.score = "win", 90, 90
            g.hold = HOLD_TIME
        elif phase == "miss":
            g.phase = "miss"
            g.time_left = 0.0
        return g

    def test_panel_is_inside_the_frame_in_every_phase(self):
        for size in ((640, 480), (320, 240), (240, 160)):
            for phase in ("play", "win", "miss"):
                frame = np.full((size[1], size[0], 3), 40, np.uint8)
                rect = draw_game(frame, self.make_game(phase), tracks=[face("happy")])
                self.assertIsNotNone(rect)
                x0, y0, x1, y1 = rect
                self.assertTrue(0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1])
                self.assertTrue(frame.any())
                self.assertGreater(int(frame[6:60, size[0] // 2].sum()), 0)

    def test_no_face_hint_draws(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        g = self.make_game("play")
        rect = draw_game(frame, g, tracks=[])
        self.assertIsNotNone(rect)
        # The hint text sits at the bottom of the panel and must leave yellow pixels.
        x0, y0, x1, y1 = rect
        bottom = frame[y1 - 14:y1, x0:x1]
        self.assertTrue(((bottom[:, :, 2] > 150) & (bottom[:, :, 1] > 100)).any())

    def test_tiny_frame_is_skipped(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        self.assertIsNone(draw_game(frame, self.make_game("play")))
        self.assertFalse(frame.any())

    def test_inactive_game_draws_nothing(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        g = HoldThatFaceGame("unused_scores.json")
        self.assertIsNone(draw_game(frame, g))
        self.assertFalse(frame.any())


if __name__ == "__main__":
    unittest.main()
