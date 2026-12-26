import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import app_session
import app_store
from emoji_draw import FACE_BGR
from emotion_model import EMOTIONS
from game import HoldThatFaceGame, load_best

W, H = 320, 240
BOX = (90, 60, 90, 100)


def make_frame():
    """Left half red (BGR 0, 0, 200), right half blue (BGR 200, 0, 0)."""
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:, :W // 2] = (0, 0, 200)
    frame[:, W // 2:] = (200, 0, 0)
    return frame


class FakeModel:
    def __init__(self, emotion="happy", top=0.94):
        self.name = "Fake model"
        self.emotion = emotion
        self.top = top

    def predict(self, face_gray):
        probs = np.full(len(EMOTIONS), (1.0 - self.top) / (len(EMOTIONS) - 1))
        probs[EMOTIONS.index(self.emotion)] = self.top
        return probs


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame_bgr, gray):
        return list(self.boxes)


class FakeCapture:
    """Stands in for cv2.VideoCapture: serves frames from a list."""

    def __init__(self, frames, fps=25.0, opened=True, loop=True):
        self.frames = list(frames)
        self.fps = fps
        self.opened = opened
        self.loop = loop
        self.i = 0
        self.released = False
        self.source = None

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        if not self.opened or not self.frames:
            return False, None
        if self.i >= len(self.frames):
            if not self.loop:
                return False, None
            self.i = 0
        frame = self.frames[self.i]
        self.i += 1
        return True, frame.copy()

    def release(self):
        self.released = True


class EngineHelperTests(unittest.TestCase):
    def test_engine_key_changes_with_model_or_detector(self):
        base = {"detector": "yunet", "min_face": 60, "model": ""}
        self.assertEqual(app_session.engine_key(base), app_session.engine_key(dict(base)))
        self.assertNotEqual(app_session.engine_key(base), app_session.engine_key(dict(base, detector="haar")))
        self.assertNotEqual(app_session.engine_key(base), app_session.engine_key(dict(base, min_face=80)))
        self.assertNotEqual(app_session.engine_key(base), app_session.engine_key(dict(base, model="m.onnx")))
        self.assertEqual(app_session.engine_key(dict(base, model="  ")), app_session.engine_key(base))

    def test_error_text(self):
        self.assertEqual(app_session.error_text(SystemExit("Couldn't download the model")), "Couldn't download the model")
        self.assertEqual(app_session.error_text(RuntimeError()), "RuntimeError")

    def test_only_one_model_or_detector_loads_at_a_time(self):
        # The first run downloads one shared file per model. Two threads loading at once
        # (the camera and a photo, say) must wait for each other instead of writing it together.
        state = {"active": 0, "max": 0}

        def work(tag):
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
            time.sleep(0.10)
            state["active"] -= 1
            return tag

        class SlowModel:
            @classmethod
            def pretrained(cls):
                return work("pretrained")

            @classmethod
            def custom(cls, path):
                return work("custom")

        def slow_detector(kind, min_face):
            return work("detector")

        original_model, original_detector = app_session.EmotionModel, app_session.make_detector
        app_session.EmotionModel, app_session.make_detector = SlowModel, slow_detector
        try:
            results, errors = [], []

            def call(fn):
                try:
                    results.append(fn())
                except BaseException as exc:      # pragma: no cover - only on a broken lock
                    errors.append(exc)

            threads = [threading.Thread(target=call, args=(fn,)) for fn in (
                lambda: app_session.load_model({"model": ""}),
                lambda: app_session.load_model({"model": "my.onnx"}),
                lambda: app_session.load_detector({"detector": "yunet", "min_face": 60}),
            )]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        finally:
            app_session.EmotionModel, app_session.make_detector = original_model, original_detector
        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), ["custom", "detector", "pretrained"])
        self.assertEqual(state["max"], 1)


class SessionTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saves = Path(self.tmp.name) / "saves"
        self.frame = make_frame()

    def start_session(self, source=("camera", 0), settings=None, frames=None, fps=25.0, opened=True,
                      loop=True, boxes=(BOX,), model=None, start=True, model_loader=None,
                      detector_error=None):
        calls = {"caps": [], "sources": []}
        if frames is None:
            frames = [self.frame]
        elif isinstance(frames, np.ndarray):
            frames = [frames]

        def capture_factory(src):
            cap = FakeCapture(frames, fps=fps, opened=opened, loop=loop)
            cap.source = src
            calls["caps"].append(cap)
            calls["sources"].append(src)
            return cap

        def detector_factory(kind, min_face):
            calls["detector_args"] = (kind, min_face)
            if detector_error:
                raise RuntimeError(detector_error)
            return FakeDetector(list(boxes))

        def loader(settings_dict):
            calls["model_settings"] = dict(settings_dict)
            return model if model is not None else FakeModel()

        s = dict(app_store.DEFAULTS)
        s.update(settings or {})
        sess = app_session.LiveSession(source, s, self.saves, capture_factory=capture_factory,
                                       detector_factory=detector_factory,
                                       model_loader=model_loader or loader)
        self.addCleanup(sess.stop)
        if start:
            sess.start()
        return sess, calls

    def wait_for(self, sess, predicate, timeout=10.0):
        """Drain events until predicate(event) is true; returns all events seen so far in this call."""
        seen = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            seen.extend(sess.events())
            for ev in seen:
                if predicate(ev):
                    return seen
            if not sess.is_alive():
                time.sleep(0.02)
                seen.extend(sess.events())
                if any(predicate(ev) for ev in seen):
                    return seen
                break
            time.sleep(0.01)
        raise AssertionError(f"timed out waiting for an event; events seen: {seen}")

    def wait_until(self, check, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            value = check()
            if value:
                return value
            time.sleep(0.02)
        raise AssertionError("timed out waiting for a condition")

    @staticmethod
    def kinds(events):
        return [e[0] for e in events]

    @staticmethod
    def first(events, kind):
        return [e for e in events if e[0] == kind][0]


class CameraSessionTests(SessionTestCase):
    def test_camera_starts_mirrors_and_reports_hud(self):
        sess, calls = self.start_session(settings={"mirror": True, "bars": False, "emoji": False,
                                                   "timeline": False, "smoothing": 0.4})
        events = self.wait_for(sess, lambda e: e[0] == "started")
        self.assertEqual(sess.snapshot()["status"], "Starting...")   # loading messages are sent before "started"
        seq, frame = self.wait_until(lambda: (lambda r: r if r[0] >= 3 and r[1] is not None else None)(sess.latest()))
        self.assertEqual(frame.shape, (H, W, 3))
        # the camera picture is mirrored: the blue right half is now on the left
        np.testing.assert_array_equal(frame[5, 5], np.array([200, 0, 0], np.uint8))
        snap = sess.snapshot()
        self.assertIn("Fake model", snap["hud"])
        self.assertIn("faces: 1", snap["hud"])
        self.assertIn("smoothing 0.40", snap["hud"])
        self.assertEqual(snap["faces"], 1)
        self.assertFalse(snap["recording"])
        self.assertFalse(snap["finished"])
        self.assertEqual(calls["sources"], [0])
        self.assertEqual(calls["detector_args"], ("yunet", 60))
        self.assertEqual(self.kinds(events), ["status", "status", "status", "started"])

        sess.stop()
        events = self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertEqual(self.first(events, "ended"), ("ended", "stopped"))
        self.assertNotIn("error", self.kinds(events))
        self.assertTrue(calls["caps"][0].released)
        self.assertFalse(sess.is_alive())
        snap = sess.snapshot()
        self.assertTrue(snap["finished"])
        self.assertFalse(snap["recording"])

    def test_screenshot_before_the_first_frame_is_reported(self):
        sess, _ = self.start_session(start=False)
        sess.send("screenshot")            # clicked while the model is still loading
        sess.start()
        ev = self.wait_for(sess, lambda e: e[0] == "screenshot")
        self.assertEqual(self.first(ev, "screenshot"), ("screenshot", "", False))
        self.wait_until(lambda: sess.latest()[0] >= 1)
        sess.send("screenshot")
        ev = self.wait_for(sess, lambda e: e[0] == "screenshot")
        path, ok = self.first(ev, "screenshot")[1], self.first(ev, "screenshot")[2]
        self.assertTrue(ok)
        self.assertTrue(Path(path).is_file())
        sess.stop()

    def test_mirror_off_and_live_options_apply_while_running(self):
        sess, _ = self.start_session(settings={"mirror": False, "bars": False, "emoji": False,
                                               "timeline": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        self.wait_until(lambda: sess.latest()[0] >= 2)
        frame = sess.latest()[1]
        np.testing.assert_array_equal(frame[5, 5], np.array([0, 0, 200], np.uint8))  # red stays on the left

        def emoji_pixels():
            f = sess.latest()[1]
            if f is None:
                return 0
            return int(np.all(f == np.array(FACE_BGR, np.uint8), axis=-1).sum())

        self.assertEqual(emoji_pixels(), 0)
        sess.send("option", key="emoji", value=True)
        seq_before = sess.latest()[0]
        self.wait_until(lambda: sess.latest()[0] > seq_before and emoji_pixels() > 200)
        sess.send("smoothing", value=0.25)
        self.wait_until(lambda: "smoothing 0.25" in sess.snapshot()["hud"])
        sess.send("option", key="emoji", value=False)
        seq2 = sess.latest()[0]
        self.wait_until(lambda: sess.latest()[0] > seq2 + 1 and emoji_pixels() == 0)
        sess.stop()

    def test_mood_log_saves_csv_and_html_and_screenshot(self):
        sess, _ = self.start_session(settings={"timeline": True, "bars": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        sess.send("log_start")
        ev = self.wait_for(sess, lambda e: e[0] == "recording" and e[1] is True)
        csv_path = Path(self.first(ev, "recording")[2])
        self.assertEqual(csv_path.parent, self.saves)
        self.assertRegex(csv_path.name, r"^mood_\d{8}-\d{6}\.csv$")
        self.wait_until(lambda: "REC" in sess.snapshot()["hud"])
        self.assertTrue(sess.snapshot()["recording"])
        time.sleep(0.40)                     # the unpaced camera loop gathers a few samples
        sess.send("log_stop")
        ev = self.wait_for(sess, lambda e: e[0] == "log_saved")
        self.assertIn(("recording", False), ev)
        saved = self.first(ev, "log_saved")
        csv_out, html_out = Path(saved[1]), Path(saved[2])
        self.assertEqual(csv_out, csv_path)
        self.assertEqual(html_out, csv_path.with_suffix(".html"))
        self.assertTrue(csv_out.is_file())
        self.assertTrue(html_out.is_file())
        self.assertIn("Emotion session report", html_out.read_text(encoding="utf-8"))
        info = app_store.read_session(csv_out)
        self.assertIsNotNone(info)
        self.assertGreaterEqual(info.samples, 2)
        self.assertEqual(len(info.faces), 1)
        self.assertEqual(info.dominant, "happy")
        self.assertFalse(sess.snapshot()["recording"])
        self.assertNotIn("REC", sess.snapshot()["hud"])

        # A second "stop" does nothing; a screenshot saves the newest picture.
        time.sleep(0.10)
        sess.send("log_stop")
        sess.send("screenshot")
        ev = self.wait_for(sess, lambda e: e[0] == "screenshot")
        self.assertNotIn("log_saved", self.kinds(ev))
        self.assertNotIn("log_empty", self.kinds(ev))
        path, ok = self.first(ev, "screenshot")[1], self.first(ev, "screenshot")[2]
        self.assertTrue(ok)
        shot = Path(path)
        self.assertEqual(shot.parent, self.saves)
        self.assertRegex(shot.name, r"^emotion_\d{8}_\d{6}\.png$")
        img = app_store.read_image(shot)
        self.assertIsNotNone(img)
        self.assertEqual(img.shape, (H, W, 3))
        sess.stop()

    def test_stopping_the_camera_saves_an_active_log(self):
        sess, calls = self.start_session(settings={"bars": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        sess.send("log_start")
        self.wait_for(sess, lambda e: e[0] == "recording" and e[1] is True)
        time.sleep(0.15)
        sess.stop()
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertIn("log_saved", self.kinds(ev))
        self.assertEqual(self.first(ev, "ended"), ("ended", "stopped"))
        saved = self.first(ev, "log_saved")
        self.assertTrue(Path(saved[1]).is_file())
        self.assertTrue(Path(saved[2]).is_file())
        self.assertTrue(calls["caps"][0].released)

    def test_empty_log_writes_nothing(self):
        sess, _ = self.start_session()
        sess.send("log_start")
        sess.send("log_stop")
        ev = self.wait_for(sess, lambda e: e[0] == "log_empty")
        self.assertEqual([k for k in self.kinds(ev) if k in ("recording", "log_saved", "log_empty", "log_error")],
                         ["recording", "recording", "log_empty"])
        self.assertFalse(list(self.saves.glob("mood_*.csv")) if self.saves.is_dir() else [])
        sess.stop()

    def test_repeated_log_start_is_ignored(self):
        sess, _ = self.start_session(settings={"bars": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        sess.send("log_start")
        sess.send("log_start")
        ev = self.wait_for(sess, lambda e: e[0] == "recording" and e[1] is True)
        time.sleep(0.15)
        self.assertEqual(self.kinds(ev).count("recording"), 1)   # the second start was ignored
        sess.send("log_stop")
        ev2 = self.wait_for(sess, lambda e: e[0] == "log_saved")
        self.assertEqual(self.kinds(ev2).count("recording"), 1)   # one stop, one save
        sess.stop()


class GameSessionTests(SessionTestCase):
    def test_game_scores_and_saves_best(self):
        probe = HoldThatFaceGame(self.saves / "probe.json", rng=random.Random(1))
        probe.start(now=0.0)
        target = probe.target
        self.assertIn(target, EMOTIONS)
        original = app_session.HoldThatFaceGame
        app_session.HoldThatFaceGame = lambda path: original(path, rng=random.Random(1))
        self.addCleanup(lambda: setattr(app_session, "HoldThatFaceGame", original))

        sess, _ = self.start_session(settings={"bars": False, "timeline": False},
                                     model=FakeModel(target, 0.97))
        self.wait_for(sess, lambda e: e[0] == "started")
        sess.send("game_toggle")
        ev = self.wait_for(sess, lambda e: e[0] == "game")
        self.assertEqual(self.first(ev, "game"), ("game", True, target, 0))
        self.assertEqual(sess.snapshot()["target"], target)
        self.assertTrue(sess.snapshot()["game_active"])

        scores = self.saves / app_store.SCORES_FILE
        best = self.wait_until(lambda: load_best(scores) if scores.is_file() and load_best(scores) > 0 else 0)
        self.wait_until(lambda: sess.snapshot()["best"] == best)
        self.assertGreaterEqual(best, 10)
        self.assertLessEqual(best, 100)

        sess.send("game_toggle")
        ev = self.wait_for(sess, lambda e: e[0] == "game_stopped")
        self.assertEqual(self.first(ev, "game_stopped"), ("game_stopped", best, best, True))
        snap = sess.snapshot()
        self.assertFalse(snap["game_active"])
        self.assertEqual(snap["best"], best)
        self.assertEqual(snap["score"], best)
        self.assertEqual(sess.snapshot()["target"], "")
        sess.stop()

    def test_stopping_the_camera_ends_a_running_game(self):
        sess, _ = self.start_session(settings={"bars": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        sess.send("game_toggle")
        self.wait_for(sess, lambda e: e[0] == "game")
        sess.stop()
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertEqual(self.kinds(ev), ["game_stopped", "ended"])
        self.assertEqual(self.first(ev, "game_stopped")[1:], (0, 0, False))
        self.assertEqual(self.first(ev, "ended"), ("ended", "stopped"))
        self.assertFalse(sess.snapshot()["game_active"])


class VideoSessionTests(SessionTestCase):
    def test_video_finishes_and_saves_its_mood_log(self):
        frames = [self.frame] * 12
        sess, calls = self.start_session(source=("video", "/tmp/some/clip.avi"), frames=frames,
                                         fps=120.0, loop=False, settings={"timeline": True})
        sess.send("log_start")
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        kinds = self.kinds(ev)
        self.assertIn("started", kinds)
        self.assertIn("log_saved", kinds)
        self.assertEqual(self.first(ev, "ended"), ("ended", "video_ended"))
        self.assertNotIn("error", kinds)
        self.assertEqual(calls["sources"], ["/tmp/some/clip.avi"])
        saved = self.first(ev, "log_saved")
        info = app_store.read_session(saved[1])
        self.assertIsNotNone(info)
        self.assertGreaterEqual(info.samples, 1)
        self.assertEqual(len(info.faces), 1)
        self.assertTrue(Path(saved[2]).is_file())
        self.assertTrue(calls["caps"][0].released)
        self.assertFalse(sess.is_alive())
        self.assertTrue(sess.snapshot()["finished"])
        self.assertFalse(sess.snapshot()["recording"])

    def test_video_plays_at_its_own_speed(self):
        sess, _ = self.start_session(source=("video", "/tmp/clip.avi"), frames=[self.frame] * 9,
                                     fps=25.0, loop=False, settings={"bars": False, "timeline": False})
        t0 = time.time()
        ev = self.wait_for(sess, lambda e: e[0] == "ended", timeout=10)
        elapsed = time.time() - t0
        self.assertEqual(self.first(ev, "ended"), ("ended", "video_ended"))
        # 9 frames at 25 fps take about 8 frame steps = 0.32 s (allow the first frame to be free)
        self.assertGreater(elapsed, 0.22)
        self.assertLess(elapsed, 3.0)
        self.assertNotIn("log_saved", self.kinds(ev))
        self.assertNotIn("recording", self.kinds(ev))

    def test_pause_freezes_the_picture_and_resume_continues(self):
        sess, _ = self.start_session(source=("video", "/tmp/clip.avi"), frames=[self.frame] * 300,
                                     fps=25.0, loop=False, settings={"bars": False})
        self.wait_for(sess, lambda e: e[0] == "started")
        self.wait_until(lambda: sess.latest()[0] >= 2)
        sess.send("pause")
        self.wait_for(sess, lambda e: e == ("paused", True))
        time.sleep(0.12)                       # let an in-flight frame finish
        seq1 = sess.latest()[0]
        time.sleep(0.35)
        seq2 = sess.latest()[0]
        self.assertEqual(seq1, seq2)
        self.assertTrue(sess.snapshot()["paused"])
        sess.send("pause")                     # a second pause is ignored
        time.sleep(0.1)
        self.assertEqual(sess.latest()[0], seq2)
        sess.send("resume")
        self.wait_for(sess, lambda e: e == ("paused", False))
        self.wait_until(lambda: sess.latest()[0] > seq2)
        self.assertFalse(sess.snapshot()["paused"])
        sess.send("resume")                    # a second resume is ignored
        sess.stop(wait=2.0)
        self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertFalse(sess.is_alive())

    def test_pause_and_resume_keep_logging_without_the_paused_time(self):
        sess, _ = self.start_session(source=("video", "/tmp/clip.avi"), frames=[self.frame] * 60,
                                     fps=30.0, loop=False, settings={"bars": False, "timeline": False})
        t_rec = None
        sess.send("log_start")
        self.wait_for(sess, lambda e: e[0] == "recording" and e[1] is True)
        t_rec = time.time()
        time.sleep(0.20)
        sess.send("pause")
        self.wait_for(sess, lambda e: e == ("paused", True))
        time.sleep(0.60)                       # a long pause must not show up in the log's clock
        sess.send("resume")
        self.wait_for(sess, lambda e: e == ("paused", False))
        ev = self.wait_for(sess, lambda e: e[0] == "ended", timeout=12)
        t_end = time.time()
        saved = self.first(ev, "log_saved")
        info = app_store.read_session(saved[1])
        self.assertIsNotNone(info)
        self.assertGreaterEqual(info.samples, 3)
        # The video holds about 2 s of content. The wall clock shows about 2.6 s because of the
        # pause; the log must stay near the video's own length (2.25 s is the largest rounded value).
        self.assertLessEqual(info.duration, 2.25)
        self.assertGreater(info.duration, 1.25)
        self.assertGreater((t_end - t_rec) - info.duration, 0.3)


class ErrorTests(SessionTestCase):
    def test_camera_that_cannot_open_reports_an_error(self):
        sess, calls = self.start_session(opened=False)
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertNotIn("started", self.kinds(ev))
        err = self.first(ev, "error")
        self.assertIn("Could not open camera 0", err[1])
        self.assertIn("Settings", err[1])
        self.assertEqual(self.first(ev, "ended"), ("ended", "error"))
        self.assertTrue(sess.snapshot()["finished"])
        self.assertTrue(calls["caps"][0].released)
        self.assertFalse(sess.is_alive())

    def test_missing_video_reports_an_error_with_the_file_name(self):
        sess, _ = self.start_session(source=("video", "/tmp/missing/clip.avi"), opened=False)
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        err = self.first(ev, "error")
        self.assertIn("clip.avi", err[1])
        self.assertEqual(self.first(ev, "ended"), ("ended", "error"))

    def test_model_failure_is_reported_and_the_camera_is_never_opened(self):
        def bad_loader(settings_dict):
            raise SystemExit("Couldn't download the FER+ model. Check your internet connection.")
        sess, calls = self.start_session(model_loader=bad_loader)
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        err = self.first(ev, "error")
        self.assertIn("Couldn't download the FER+ model", err[1])
        self.assertEqual(self.first(ev, "ended"), ("ended", "error"))
        self.assertEqual(calls["caps"], [])
        self.assertNotIn("started", self.kinds(ev))

    def test_detector_failure_is_reported(self):
        sess, calls = self.start_session(detector_error="no face detector here")
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        err = self.first(ev, "error")
        self.assertIn("no face detector here", err[1])
        self.assertEqual(self.first(ev, "ended"), ("ended", "error"))
        self.assertNotIn("started", self.kinds(ev))
        self.assertEqual(calls["caps"], [])
        self.assertTrue(sess.snapshot()["finished"])

    def test_camera_that_stops_sending_frames_reports_an_error(self):
        sess, calls = self.start_session(frames=[self.frame] * 4, loop=False)
        ev = self.wait_for(sess, lambda e: e[0] == "ended")
        self.assertIn("started", self.kinds(ev))
        err = self.first(ev, "error")
        self.assertIn("Camera 0 stopped sending frames", err[1])
        self.assertEqual(self.first(ev, "ended"), ("ended", "error"))
        self.assertFalse(sess.is_alive())
        self.assertTrue(calls["caps"][0].released)


if __name__ == "__main__":
    unittest.main()
