import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import app_store
from emotion_model import EMOTIONS
from face_tracker import Track
from mood_log import MoodLog


def make_track(track_id, emotion, top=0.8):
    probs = np.full(len(EMOTIONS), (1 - top) / (len(EMOTIONS) - 1))
    probs[EMOTIONS.index(emotion)] = top
    return Track(track_id, np.array([10, 10, 50, 50], float), probs)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saves = Path(self.tmp.name) / "saves"

    def test_defaults_and_saves_folder(self):
        self.assertEqual(app_store.clean_settings({}), app_store.DEFAULTS)
        self.assertEqual(app_store.clean_settings(None), app_store.DEFAULTS)
        self.assertEqual(app_store.clean_settings(["not", "a", "dict"]), app_store.DEFAULTS)
        self.assertEqual(app_store.default_saves_dir(), app_store.APP_DIR / "saves")
        # a fresh folder has no settings file yet: defaults are used
        self.assertEqual(app_store.load_settings(self.saves), app_store.DEFAULTS)

    def test_clean_settings_clamps_and_repairs(self):
        s = app_store.clean_settings({
            "camera": "99", "detector": "HAAR", "min_face": "5", "model": "  /x/m.onnx ",
            "smoothing": "5", "emoji": True, "mirror": False, "bars": "yes", "unknown": 1,
        })
        self.assertEqual(set(s), set(app_store.DEFAULTS))       # unknown keys are dropped
        self.assertEqual(s["camera"], 9)
        self.assertEqual(s["detector"], "haar")
        self.assertEqual(s["min_face"], 20)
        self.assertEqual(s["model"], "/x/m.onnx")
        self.assertEqual(s["smoothing"], 0.95)
        self.assertTrue(s["emoji"])
        self.assertFalse(s["mirror"])
        self.assertTrue(s["bars"])                              # not a bool -> default stays
        self.assertEqual(app_store.clean_settings({"camera": -4, "detector": "nope", "smoothing": "x"})["camera"], 0)
        self.assertEqual(app_store.clean_settings({"detector": "nope"})["detector"], "yunet")
        self.assertEqual(app_store.clean_settings({"smoothing": float("nan")})["smoothing"], 0.7)
        self.assertEqual(app_store.clean_settings({"model": 123})["model"], "")

    def test_save_and_load_roundtrip(self):
        s = dict(app_store.DEFAULTS, emoji=True, smoothing=0.55, camera=2, detector="haar", model="/m.onnx")
        self.assertTrue(app_store.save_settings(s, self.saves))
        path = self.saves / "settings.json"
        self.assertTrue(path.is_file())
        self.assertEqual(app_store.load_settings(self.saves), app_store.clean_settings(s))
        self.assertEqual(set(json.loads(path.read_text(encoding="utf-8"))), set(app_store.DEFAULTS))

    def test_damaged_or_partial_file_falls_back_gracefully(self):
        self.saves.mkdir(parents=True)
        (self.saves / "settings.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(app_store.load_settings(self.saves), app_store.DEFAULTS)
        (self.saves / "settings.json").write_text("[1, 2, 3]", encoding="utf-8")
        self.assertEqual(app_store.load_settings(self.saves), app_store.DEFAULTS)
        (self.saves / "settings.json").write_text('{"emoji": true, "camera": 2}', encoding="utf-8")
        loaded = app_store.load_settings(self.saves)
        self.assertTrue(loaded["emoji"])
        self.assertEqual(loaded["camera"], 2)
        self.assertEqual(loaded["min_face"], 60)

    def test_error_log_appends_a_timestamped_note(self):
        app_store.write_error_log("boom", self.saves)
        app_store.write_error_log("boom again", self.saves)
        text = (self.saves / app_store.ERROR_LOG).read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("boom", lines[0])
        self.assertRegex(lines[0], r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] ")

    def test_resolve_user_path(self):
        self.assertEqual(app_store.resolve_user_path("fer2013"), app_store.APP_DIR / "fer2013")
        absolute = Path(self.tmp.name) / "x"
        self.assertEqual(app_store.resolve_user_path(str(absolute)), absolute)
        self.assertEqual(app_store.resolve_user_path("  fer2013  "), app_store.APP_DIR / "fer2013")


class PathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_new_names_are_timestamped_and_unique(self):
        now = time.mktime((2026, 12, 26, 15, 42, 2, 0, 0, -1))
        first = app_store.new_mood_log_path(self.dir, now=now)
        self.assertEqual(first, self.dir / "mood_20261226-154202.csv")
        # a second save in the same second gets a new name at once, before any file is written
        second = app_store.new_mood_log_path(self.dir, now=now)
        self.assertEqual(second.name, "mood_20261226-154202_2.csv")
        first.write_text("one", encoding="utf-8")
        third = app_store.new_mood_log_path(self.dir, now=now)
        self.assertEqual(third.name, "mood_20261226-154202_3.csv")
        shot = app_store.new_screenshot_path(self.dir, now=now)
        self.assertEqual(shot.name, "emotion_20261226_154202.png")
        shot.write_text("x", encoding="utf-8")
        self.assertEqual(app_store.new_screenshot_path(self.dir, now=now).name, "emotion_20261226_154202_2.png")

        photo = app_store.new_photo_result_path("C:/pics/My Photo (1).jpg", self.dir, now=now)
        self.assertEqual(photo.name, "photo_My_Photo_1_20261226_154202.png")
        self.assertEqual(app_store.new_photo_result_path("C:/pics/!!!.jpg", self.dir, now=now).name,
                         "photo_photo_20261226_154202.png")

    def test_images_round_trip_with_unicode_paths(self):
        rng = np.random.default_rng(3)
        img = rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)
        path = self.dir / "fötö ü 写真.png"
        self.assertTrue(app_store.write_image(path, img))
        back = app_store.read_image(path)
        np.testing.assert_array_equal(back, img)
        # a name without an extension is still written as PNG
        no_ext = self.dir / "photo"
        self.assertTrue(app_store.write_image(no_ext, img))
        self.assertTrue(no_ext.is_file())
        np.testing.assert_array_equal(app_store.read_image(no_ext), img)
        # an unsupported format, a missing file and a broken file fail quietly
        self.assertFalse(app_store.write_image(self.dir / "x.zzz", img))
        self.assertIsNone(app_store.read_image(self.dir / "nope.png"))
        broken = self.dir / "broken.png"
        broken.write_bytes(b"this is not an image")
        self.assertIsNone(app_store.read_image(broken))
        empty = self.dir / "empty.png"
        empty.write_bytes(b"")
        self.assertIsNone(app_store.read_image(empty))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saves = Path(self.tmp.name) / "saves"

    def make_log(self, name, calls, start=1000.0):
        """calls: list of (seconds after start, [(track id, emotion), ...])"""
        log = MoodLog(self.saves / name)
        for offset, faces in calls:
            log.log([make_track(tid, emo) for tid, emo in faces], start + offset)
        return log.save()

    def two_face_log(self, name="mood_20260102-090000.csv"):
        return self.make_log(name, [
            (0.0, [(1, "happy"), (2, "sad")]),
            (0.30, [(1, "happy"), (2, "sad")]),
            (0.60, [(1, "sad")]),
        ])

    def test_read_session_matches_the_mood_log(self):
        csv_path, html_path = self.two_face_log()
        info = app_store.read_session(csv_path)
        self.assertIsNotNone(info)
        self.assertEqual(info.name, "mood_20260102-090000")
        self.assertEqual(info.csv_path, csv_path)
        self.assertEqual(info.html_path, html_path)
        self.assertTrue(info.html_ready)
        self.assertEqual(info.when, "02 Jan 2026, 09:00")
        self.assertEqual(info.samples, 5)
        self.assertEqual(info.dominant, "sad")
        self.assertAlmostEqual(info.shares["sad"], 0.6)
        self.assertAlmostEqual(sum(info.shares.values()), 1.0)
        # recorded time = moments at which at least one face was sampled: 3 moments x 0.25 s
        self.assertAlmostEqual(info.duration, 0.75)
        self.assertEqual([f.track_id for f in info.faces], [1, 2])
        face1, face2 = info.faces
        self.assertEqual((face1.samples, face1.dominant), (3, "happy"))
        self.assertAlmostEqual(face1.share, 2 / 3)
        self.assertAlmostEqual(face1.duration, 0.75)
        self.assertEqual((face2.samples, face2.dominant), (2, "sad"))
        self.assertAlmostEqual(face2.share, 1.0)
        self.assertAlmostEqual(face2.duration, 0.5)

    def test_list_sessions_is_newest_first_and_skips_broken_files(self):
        self.two_face_log("mood_20260101-100000.csv")
        self.two_face_log("mood_20260102-090000.csv")
        self.saves.mkdir(parents=True, exist_ok=True)
        (self.saves / "mood_20990101-000000.csv").write_text("not,a,mood,log\n1,2,3,4\n", encoding="utf-8")
        (self.saves / "mood_20990102-000000.csv").write_text("time_s,track_id,emotion,confidence\n", encoding="utf-8")
        (self.saves / "mood_20990103-000000.csv").write_bytes(b"\xff\xfe broken bytes")
        (self.saves / "other.csv").write_text("time_s,track_id,emotion,confidence\n0,1,happy,0.9\n", encoding="utf-8")
        infos = app_store.list_sessions(self.saves)
        self.assertEqual([i.name for i in infos], ["mood_20260102-090000", "mood_20260101-100000"])
        self.assertEqual(app_store.list_sessions(self.saves).__class__, list)
        self.assertEqual(app_store.list_sessions(Path(self.tmp.name) / "missing"), [])

    def test_html_ready_follows_the_file(self):
        csv_path, html_path = self.two_face_log()
        html_path.unlink()
        info = app_store.read_session(csv_path)
        self.assertFalse(info.html_ready)

    def test_rows_with_unknown_emotions_or_bad_numbers_are_ignored(self):
        self.saves.mkdir(parents=True)
        path = self.saves / "mood_20260103-101500.csv"
        path.write_text(
            "time_s,track_id,emotion,confidence,happy,sad,angry,surprised,fear,disgust,neutral\n"
            "0.00,1,happy,0.9,0.9,0.01,0.01,0.01,0.01,0.01,0.05\n"
            "oops,1,happy,0.9,0.9,0.01,0.01,0.01,0.01,0.01,0.05\n"
            "0.25,1,bored,0.5,0,0,0,0,0,0,1\n"
            "0.50,1,sad,0.7,0.1,0.7,0.05,0.05,0.05,0.0,0.05\n",
            encoding="utf-8")
        info = app_store.read_session(path)
        self.assertIsNotNone(info)
        self.assertEqual(info.samples, 2)
        self.assertEqual(info.dominant, "happy")     # a tie goes to the earlier emotion
        self.assertAlmostEqual(info.shares["happy"], 0.5)
        self.assertAlmostEqual(info.duration, 0.5)
        self.assertEqual(info.when, "03 Jan 2026, 10:15")


class OpenPathTests(unittest.TestCase):
    def test_missing_path_returns_false_without_opening_anything(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(app_store.open_path(Path(d) / "nope.html"))


if __name__ == "__main__":
    unittest.main()
