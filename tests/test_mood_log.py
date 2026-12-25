import csv
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from emoji_draw import COLORS
from emotion_model import EMOTIONS
from face_tracker import Track
from mood_log import (MoodLog, SAMPLE_INTERVAL, _fmt_tick, build_report_html, build_timeline_svg,
                      default_log_path, draw_timeline, resolve_log_path, seconds_text)


def probs_of(emotion, top=0.8):
    p = np.full(len(EMOTIONS), (1 - top) / (len(EMOTIONS) - 1))
    p[EMOTIONS.index(emotion)] = top
    return p


def face(emotion, track_id=1):
    return Track(track_id, np.array([10, 10, 80, 80], float), probs_of(emotion))


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = MoodLog(Path(self.tmp.name) / "mood.csv")

    def test_samples_wait_for_the_interval(self):
        self.assertEqual(self.log.log([face("happy")], now=100.0), 1)
        self.assertEqual(self.log.log([face("happy")], now=100.1), 0)
        self.assertEqual(self.log.log([face("happy")], now=100.24), 0)
        self.assertEqual(self.log.log([face("happy")], now=100.25), 1)
        self.assertEqual(len(self.log.samples), 2)
        self.assertAlmostEqual(self.log.samples[0].t, 0.0)
        self.assertAlmostEqual(self.log.samples[1].t, 0.25)

    def test_every_visible_face_gets_a_sample(self):
        added = self.log.log([face("happy", 1), face("sad", 2)], now=50.0)
        self.assertEqual(added, 2)
        self.assertEqual([(s.track_id, s.emotion) for s in self.log.samples], [(1, "happy"), (2, "sad")])
        self.assertAlmostEqual(self.log.samples[0].confidence, 0.8)
        self.assertEqual(len(self.log.samples[0].probs), len(EMOTIONS))

    def test_empty_frame_adds_no_sample(self):
        self.assertEqual(self.log.log([], now=10.0), 0)
        self.assertEqual(self.log.log([face("happy")], now=10.01), 1)  # first real sample comes at once
        self.assertAlmostEqual(self.log.samples[0].t, 0.01)  # time is counted from the start of the log

    def test_elapsed(self):
        self.assertIsNone(self.log.elapsed(10.0))
        self.log.log([face("happy")], now=100.0)
        self.assertAlmostEqual(self.log.elapsed(103.5), 3.5)

    def test_bad_probabilities_are_skipped(self):
        bad = Track(9, np.array([0, 0, 10, 10], float), np.array([0.5, 0.5]))
        self.assertEqual(self.log.log([bad], now=1.0), 0)
        self.assertEqual(self.log.samples, [])


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = MoodLog(Path(self.tmp.name) / "mood.csv")
        self.log.log([face("happy", 1)], now=0.0)
        self.log.log([face("happy", 1)], now=0.25)
        self.log.log([face("sad", 1), face("angry", 2)], now=0.50)

    def test_summary_math(self):
        s = self.log.summary()
        self.assertEqual(s.total_samples, 4)
        self.assertAlmostEqual(s.duration, 0.75)  # 0.50 span + one 0.25 interval
        self.assertEqual(s.dominant, "happy")
        self.assertAlmostEqual(sum(s.shares.values()), 1.0)
        self.assertAlmostEqual(s.shares["happy"], 0.5)
        self.assertAlmostEqual(s.shares["sad"], 0.25)
        self.assertAlmostEqual(s.shares["angry"], 0.25)
        self.assertEqual([f.track_id for f in s.faces], [1, 2])
        f1, f2 = s.faces
        self.assertEqual(s.duration, 0.75)  # three sampled moments x 0.25 s
        self.assertEqual(f1.samples, 3)
        self.assertAlmostEqual(f1.shares["happy"], 2 / 3)
        self.assertAlmostEqual(f1.shares["sad"], 1 / 3)
        self.assertEqual(f1.dominant, "happy")
        self.assertAlmostEqual(f1.duration, 0.75)
        self.assertAlmostEqual(f1.mean_confidence, 0.8)
        self.assertEqual(f2.samples, 1)
        self.assertEqual(f2.dominant, "angry")
        self.assertAlmostEqual(f2.duration, 0.25)
        self.assertEqual(f2.label, "Face 2")

    def test_empty_summary(self):
        empty = MoodLog(Path(self.tmp.name) / "empty.csv").summary()
        self.assertEqual(empty.total_samples, 0)
        self.assertEqual(empty.duration, 0.0)
        self.assertIsNone(empty.dominant)
        self.assertEqual(empty.faces, [])

    def test_gaps_are_not_counted_as_recorded_time(self):
        log = MoodLog("unused.csv")
        log.log([face("happy")], now=0.0)
        log.log([face("happy")], now=10.0)  # a long break with no face in view
        s = log.summary()
        self.assertAlmostEqual(s.duration, 0.5)  # two sampled moments x 0.25 s
        self.assertAlmostEqual(s.faces[0].duration, 0.5)
        svg = build_timeline_svg(s, log.samples, SAMPLE_INTERVAL)
        self.assertIn("10s</text>", svg)  # the chart still spreads the samples over the real time
        self.assertIn("2s</text>", svg)   # ticks cover the whole span, including the gap


class SaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def make_log(self, name="mood.csv"):
        log = MoodLog(self.dir / "sub" / name)
        log.log([face("happy", 1)], now=0.0)
        log.log([face("happy", 1)], now=0.25)
        log.log([face("sad", 1), face("angry", 2)], now=0.50)
        return log

    def test_empty_log_saves_nothing(self):
        log = MoodLog(self.dir / "none.csv")
        self.assertIsNone(log.save())
        self.assertFalse(log.csv_path.exists())
        self.assertFalse(log.html_path.exists())

    def test_save_writes_csv_and_html(self):
        log = self.make_log()
        saved = log.save()
        self.assertEqual(saved, (log.csv_path, log.html_path))
        self.assertTrue(log.csv_path.is_file())  # parent folder was created too
        self.assertTrue(log.html_path.is_file())
        with open(log.csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["time_s", "track_id", "emotion", "confidence", *EMOTIONS])
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[1][:4], ["0.00", "1", "happy", "0.800"])
        self.assertEqual(len(rows[1]), 4 + len(EMOTIONS))
        self.assertEqual(rows[4][:3], ["0.50", "2", "angry"])
        self.assertAlmostEqual(float(rows[4][6]), 0.8, places=3)  # angry probability of face 2
        html = log.html_path.read_text(encoding="utf-8")
        for must in ("<!doctype html>", "Emotion session report", "<svg", "Face 1", "Face 2",
                     "happy", "angry", "sad", "0.75", "Made with emotion-detector",
                     "3 samples", "1 sample &middot;"):
            self.assertIn(must, html)
        self.assertNotIn("1 samples", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_html_escapes_the_title(self):
        log = self.make_log()
        s = log.summary()
        html = build_report_html(s, log.samples, title="<script>alert(1)</script>", stamp="now")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_timeline_is_bucketed_for_long_sessions(self):
        log = MoodLog(self.dir / "long.csv")
        emotions = ["happy", "sad", "angry"]
        for i in range(700):
            log.log([face(emotions[i % 3], 1)], now=i * SAMPLE_INTERVAL)
        self.assertEqual(len(log.samples), 700)
        s = log.summary()
        svg = build_timeline_svg(s, log.samples, SAMPLE_INTERVAL)
        self.assertLessEqual(svg.count("<rect"), 602)  # one background lane + at most 600 buckets
        self.assertGreater(svg.count("<rect"), 400)
        html = build_report_html(s, log.samples, SAMPLE_INTERVAL)
        self.assertLess(len(html), 400_000)
        self.assertIn("Face 1", svg)

    def test_timeline_svg_has_axis_labels(self):
        log = self.make_log()
        svg = build_timeline_svg(log.summary(), log.samples, SAMPLE_INTERVAL)
        self.assertTrue(svg.startswith("<svg"))
        self.assertTrue(svg.endswith("</svg>"))
        self.assertIn("Face 1", svg)
        self.assertIn("Face 2", svg)
        self.assertIn("s</text>", svg)


class HelperTests(unittest.TestCase):
    def test_seconds_text(self):
        self.assertEqual(seconds_text(5), "5.0 s")
        self.assertEqual(seconds_text(45), "45 s")
        self.assertEqual(seconds_text(125), "2 min 05 s")
        self.assertEqual(seconds_text(3725), "1 h 02 min")
        self.assertEqual(seconds_text(-4), "0.0 s")

    def test_tick_labels(self):
        self.assertEqual(_fmt_tick(0.5, 0.25), "0.5s")
        self.assertEqual(_fmt_tick(30, 5), "30s")
        self.assertEqual(_fmt_tick(60, 10), "1:00")
        self.assertEqual(_fmt_tick(1200, 600), "20:00")
        self.assertEqual(_fmt_tick(3600, 600), "1:00:00")

    def test_resolve_log_path(self):
        self.assertEqual(resolve_log_path("logs/mood.csv"), Path("logs/mood.csv"))
        self.assertEqual(resolve_log_path("out/MOOD.CSV"), Path("out/MOOD.CSV"))
        folder = resolve_log_path("out/mood_logs")
        self.assertEqual(folder.parent, Path("out/mood_logs"))
        self.assertRegex(folder.name, r"^mood_\d{8}-\d{6}\.csv$")
        self.assertEqual(resolve_log_path("mood.html"), Path("mood.html"))  # a file name, not a folder
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "notes.txt"
            existing.write_text("x")
            self.assertEqual(resolve_log_path(existing), existing)
            self.assertEqual(resolve_log_path(Path(d)).parent, Path(d))

    def test_default_log_path(self):
        p = default_log_path("mydir", now=1_700_000_000)
        self.assertEqual(p.parent, Path("mydir"))
        self.assertRegex(p.name, r"^mood_\d{8}-\d{6}\.csv$")


class TimelineDrawTests(unittest.TestCase):
    def make_log(self):
        log = MoodLog("unused.csv")
        for i in range(8):
            log.log([face("happy" if i < 4 else "sad", 1)], now=i * 0.25)
        return log

    def test_timeline_draws_colours_inside_a_panel(self):
        log = self.make_log()
        frame = np.zeros((480, 640, 3), np.uint8)
        rect = draw_timeline(frame, log.samples, log.elapsed(2.0), window=30.0)
        self.assertIsNotNone(rect)
        x0, y0, x1, y1 = rect
        self.assertTrue(0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480)
        happy_px = int(np.all(frame[y0:y1, x0:x1] == COLORS["happy"], axis=-1).sum())
        sad_px = int(np.all(frame[y0:y1, x0:x1] == COLORS["sad"], axis=-1).sum())
        self.assertGreater(happy_px, 20)
        self.assertGreater(sad_px, 20)

    def test_old_samples_outside_the_window_leave_no_colour(self):
        log = self.make_log()
        frame = np.zeros((480, 640, 3), np.uint8)
        rect = draw_timeline(frame, log.samples, log.elapsed(200.0), window=10.0)
        self.assertIsNotNone(rect)
        for emo in ("happy", "sad"):
            self.assertEqual(int(np.all(frame == COLORS[emo], axis=-1).sum()), 0)

    def test_track_filter_uses_only_that_face(self):
        log = self.make_log()
        log.log([face("angry", 2)], now=3.0)
        frame = np.zeros((480, 640, 3), np.uint8)
        rect = draw_timeline(frame, log.samples, log.elapsed(3.2), track_id=2, window=30.0)
        self.assertIsNotNone(rect)
        self.assertGreater(int(np.all(frame == COLORS["angry"], axis=-1).sum()), 0)
        self.assertEqual(int(np.all(frame == COLORS["happy"], axis=-1).sum()), 0)

    def test_missing_track_or_no_samples_draws_nothing(self):
        log = self.make_log()
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNone(draw_timeline(frame, log.samples, log.elapsed(2.0), track_id=99))
        self.assertIsNone(draw_timeline(frame, [], 1.0))
        self.assertIsNone(draw_timeline(frame, log.samples, None))
        self.assertFalse(frame.any())

    def test_tiny_frames_are_skipped(self):
        log = self.make_log()
        small = np.zeros((80, 100, 3), np.uint8)
        self.assertIsNone(draw_timeline(small, log.samples, log.elapsed(2.0)))
        self.assertFalse(small.any())


if __name__ == "__main__":
    unittest.main()
