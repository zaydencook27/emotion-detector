import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import emotion_cam as cam
from emotion_model import EMOTIONS


def probs_of(emotion, top=0.82):
    p = np.full(len(EMOTIONS), (1 - top) / (len(EMOTIONS) - 1))
    p[EMOTIONS.index(emotion)] = top
    return p


class FakeModel:
    name = "Fake model"

    def __init__(self, emotion="happy"):
        self.emotion = emotion

    def predict(self, face_gray):
        return probs_of(self.emotion)


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame_bgr, gray):
        return list(self.boxes)


class RunImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(1)
        self.photo = self.dir / "photo.png"
        self.pixels = rng.integers(0, 255, (360, 480, 3), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.photo), self.pixels))

    def test_out_file_has_the_face_drawn(self):
        out = self.dir / "out.png"
        tracks = cam.run_image(self.photo, FakeDetector([(150, 80, 140, 150)]), FakeModel("happy"),
                               show_bars=True, out_path=out, show_emoji=True)
        self.assertEqual(len(tracks), 1)
        self.assertTrue(out.is_file())
        result = cv2.imread(str(out))
        self.assertEqual(result.shape, self.pixels.shape)
        self.assertGreater(int((result != self.pixels).any(axis=-1).sum()), 500)

    def test_no_face_saves_an_unchanged_copy(self):
        out = self.dir / "out_empty.png"
        tracks = cam.run_image(self.photo, FakeDetector([]), FakeModel(), show_bars=True, out_path=out)
        self.assertEqual(tracks, [])
        result = cv2.imread(str(out))
        np.testing.assert_array_equal(result, self.pixels)

    def test_missing_image(self):
        with self.assertRaises(SystemExit):
            cam.run_image(self.dir / "nope.png", FakeDetector([]), FakeModel(), True, self.dir / "o.png")


class RunStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.dir)  # screenshots and any default files land in the temp folder
        self.addCleanup(os.chdir, self._cwd)
        self.orig = {name: getattr(cv2, name) for name in
                     ("namedWindow", "imshow", "destroyAllWindows", "getWindowProperty", "waitKey")}
        self.addCleanup(self._restore_cv2)

        self.shown = []
        self.keys = {}
        self.frame_no = {"i": 0}

        def wait_key(ms):
            i = self.frame_no["i"]
            self.frame_no["i"] += 1
            k = self.keys.get(i, 255)
            return ord(k) if isinstance(k, str) else k

        cv2.namedWindow = lambda *a, **k: None
        cv2.imshow = lambda name, img: self.shown.append(img.copy())
        cv2.destroyAllWindows = lambda *a, **k: None
        cv2.getWindowProperty = lambda *a, **k: 1.0
        cv2.waitKey = wait_key

    def _restore_cv2(self):
        for name, fn in self.orig.items():
            setattr(cv2, name, fn)

    def make_clip(self, frames=36, name="clip.avi"):
        path = self.dir / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 240))
        if not writer.isOpened():
            self.skipTest("this OpenCV build cannot write MJPG video")
        for _ in range(frames):
            writer.write(np.full((240, 320, 3), 40, np.uint8))
        writer.release()
        return path

    def test_keys_drive_every_feature_and_save_the_log(self):
        clip = self.make_clip(36)
        log_csv = self.dir / "logs" / "mood.csv"
        args = types.SimpleNamespace(smoothing=0.5, no_bars=False, emoji=False, log=str(log_csv),
                                     game=False, scores=str(self.dir / "scores.json"))
        self.keys = {0: "h", 1: "h", 2: "e", 3: "b", 4: "b", 5: "g", 11: "g", 12: "l",
                     13: "l", 14: "t", 15: "t", 16: "+", 17: "-", 18: "m", 19: "s", 20: "q"}
        cam.run_stream(str(clip), FakeDetector([(90, 60, 120, 130)]), FakeModel("happy"), args)

        self.assertEqual(self.frame_no["i"], 21)  # quit on 'q' at frame 20
        self.assertEqual(len(self.shown), 21)
        self.assertTrue(log_csv.is_file())
        self.assertTrue(log_csv.with_suffix(".html").is_file())
        with open(log_csv, encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertTrue(lines[0].startswith("time_s,track_id,emotion,confidence,"))
        self.assertGreaterEqual(len(lines), 2)
        self.assertIn("happy", lines[1])
        html = log_csv.with_suffix(".html").read_text(encoding="utf-8")
        self.assertIn("Emotion session report", html)
        # 'e' turned emoji on after frame 2: the face badge shows on frame 3 and later.
        self.assertFalse(np.array_equal(self.shown[2], self.shown[3]))
        # 'g' at frame 5 started the game: the top panel is drawn on frame 6 but not frame 5.
        top6 = self.shown[6][:112].astype(int)
        top5 = self.shown[5][:112].astype(int)
        self.assertGreater(int(np.abs(top6 - top5).sum()), 1000)
        # screenshots are written to the working folder
        self.assertTrue(list(self.dir.glob("emotion_*.png")))

    def test_game_and_log_from_start_and_auto_stop_at_video_end(self):
        clip = self.make_clip(20)
        log_csv = self.dir / "run" / "mood.csv"
        scores = self.dir / "scores.json"
        args = types.SimpleNamespace(smoothing=0.7, no_bars=True, emoji=True, log=str(log_csv),
                                     game=True, scores=str(scores))
        cam.run_stream(str(clip), FakeDetector([(90, 60, 120, 130)]), FakeModel("sad"), args)
        self.assertEqual(len(self.shown), 20)  # no 'q': ran to the end of the video
        self.assertTrue(log_csv.is_file())
        self.assertTrue(log_csv.with_suffix(".html").is_file())
        # the game HUD is on every frame (panel at the top centre darkens the grey frames)
        self.assertLess(int(self.shown[0][10, 160, 0]), 40)

    def test_short_video_with_no_keys_finishes_at_the_end(self):
        clip = self.make_clip(6, name="small.avi")
        args = types.SimpleNamespace(smoothing=0.7, no_bars=False, emoji=True, log=None, game=False,
                                     scores=str(self.dir / "s.json"))
        cam.run_stream(str(clip), FakeDetector([(90, 60, 120, 130)]), FakeModel("angry"), args)
        self.assertEqual(len(self.shown), 6)

    def test_unopenable_source(self):
        args = types.SimpleNamespace(smoothing=0.7, no_bars=False, emoji=False, log=None, game=False,
                                     scores="s.json")
        with self.assertRaises(SystemExit):
            cam.run_stream(str(self.dir / "missing.avi"), FakeDetector([]), FakeModel(), args)


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        err = io.StringIO()
        with redirect_stderr(err):
            try:
                cam.main(argv)
                code = 0
            except SystemExit as e:
                code = e.code
        return code, err.getvalue()

    def test_bad_combinations_are_rejected(self):
        cases = [
            ["--image", "a.jpg", "--video", "b.mp4"],
            ["--image", "a.jpg", "--log", "mood.csv"],
            ["--image", "a.jpg", "--game"],
            ["--out", "x.png"],
            ["--smoothing", "2.0"],
            ["--min-face", "0"],
        ]
        for argv in cases:
            code, err = self.run_cli(argv)
            self.assertNotEqual(code, 0, argv)
            self.assertTrue(err.strip(), argv)

    def test_missing_model_file_gives_a_clear_error(self):
        with tempfile.TemporaryDirectory() as d:
            code, err = self.run_cli(["--model", str(Path(d) / "nope.onnx"), "--image", "x.jpg"])
            self.assertNotEqual(code, 0)
            self.assertIn("Can't find model file", err)


if __name__ == "__main__":
    unittest.main()
