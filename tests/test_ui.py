import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import emotion_cam as cam
from emoji_draw import COLORS, FACE_BGR, color_hex, draw_emoji, draw_emoji_badge
from emotion_model import EMOTIONS
from face_tracker import Track


def probs_of(**weights):
    p = np.zeros(len(EMOTIONS))
    for emo, value in weights.items():
        p[EMOTIONS.index(emo)] = value
    return p


def canvas(h=480, w=640, shade=50):
    return np.full((h, w, 3), shade, np.uint8)


class ColourTests(unittest.TestCase):
    def test_colour_hex(self):
        self.assertEqual(color_hex("happy"), "#FFD700")
        self.assertEqual(color_hex("sad"), "#2878C8")
        self.assertEqual(color_hex("angry"), "#E62828")
        self.assertEqual(set(COLORS), set(EMOTIONS))


class LabelTests(unittest.TestCase):
    def test_label_box_stays_inside_the_frame(self):
        text = ">: ( surprised 100%"
        for w, h in ((512, 512), (640, 480), (320, 240), (200, 150)):
            for org in ((0, 0), (w, 0), (0, h), (w - 30, 30), (w // 2, h // 2), (w + 50, h + 50), (-20, -10)):
                x0, y0, x1, y1 = cam.label_rect(text, org, w, h)
                self.assertTrue(0 <= x0 < x1 <= w, (w, h, org, (x0, y0, x1, y1)))
                self.assertTrue(0 <= y0 < y1 <= h, (w, h, org, (x0, y0, x1, y1)))

    def test_draw_label_uses_the_box(self):
        frame = canvas()
        rect = cam.label_rect("happy 90%", (100, 100), 640, 480)
        before = frame.copy()
        cam.draw_label(frame, "happy 90%", (100, 100), COLORS["happy"])
        x0, y0, x1, y1 = rect
        outside = np.ones(frame.shape[:2], bool)
        outside[y0:y1 + 1, x0:x1 + 1] = False
        np.testing.assert_array_equal(frame[outside], before[outside])
        self.assertGreater(int((frame != before).any(axis=-1).sum()), 50)


class BarChartTests(unittest.TestCase):
    def test_panel_rect_always_fits_the_frame(self):
        for w, h in ((640, 480), (512, 512), (320, 240), (200, 150), (160, 120), (100, 100)):
            for x, y in ((0, 0), (w - 10, h - 10), (w + 50, h + 50), (-50, -50), (w // 2, h // 2), (w, 0)):
                rect = cam.bar_panel_rect(w, h, x, y)
                self.assertIsNotNone(rect, (w, h, x, y))
                x0, y0, x1, y1 = rect
                self.assertTrue(0 <= x0 < x1 <= w, (w, h, x, y, rect))
                self.assertTrue(0 <= y0 < y1 <= h, (w, h, x, y, rect))

    def test_frames_too_small_return_none(self):
        self.assertIsNone(cam.bar_panel_rect(64, 64, 0, 0))
        self.assertIsNone(cam.bar_panel_rect(63, 500, 0, 0))
        self.assertIsNone(cam.bar_panel_rect(500, 63, 0, 0))
        tiny = np.zeros((64, 64, 3), np.uint8)
        self.assertIsNone(cam.draw_bars(tiny, probs_of(neutral=1.0), 0, 0))
        self.assertFalse(tiny.any())

    def test_no_bars_are_cut_off_at_the_bottom_of_a_512_photo(self):
        # This is the original bug: face box (207, 182, 145, 206) put the chart at y=396
        # on a 512x512 photo, and the last rows fell off the bottom edge.
        frame = canvas(512, 512, shade=60)
        before = frame.copy()
        probs = probs_of(happy=0.01, sad=0.05, neutral=0.94)
        rect = cam.draw_bars(frame, probs, 207, 396)
        self.assertIsNotNone(rect)
        x0, y0, x1, y1 = rect
        self.assertLessEqual(y1, 512)
        self.assertLessEqual(x1, 512)
        self.assertEqual(rect, cam.bar_panel_rect(512, 512, 207, 396))
        outside = np.ones(frame.shape[:2], bool)
        outside[y0:y1, x0:x1] = False
        np.testing.assert_array_equal(frame[outside], before[outside])
        # The "neutral" row is the last one, and its bar must be visible inside the panel.
        layout = cam._bars_layout(512, 512)
        last_row_top = y1 - layout["pad"] - layout["row_h"]
        band = frame[last_row_top:y1, x0:x1]
        self.assertGreater(int(np.all(band == COLORS["neutral"], axis=-1).sum()), 10)

    def test_bars_stay_inside_for_small_and_odd_frames(self):
        rng = np.random.default_rng(0)
        for w, h in ((640, 480), (320, 240), (200, 150), (160, 120), (100, 100), (90, 90)):
            frame = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
            for emo in ("happy", "disgust", "neutral"):
                probs = probs_of(**{emo: 1.0})
                rect = cam.draw_bars(frame.copy(), probs, w - 5, h - 5)
                if rect is None:
                    continue
                x0, y0, x1, y1 = rect
                self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)

    def test_draw_bars_handles_bad_probabilities(self):
        frame = canvas()
        rect = cam.draw_bars(frame, np.array([0.5, 0.5]), 10, 10)  # too short
        self.assertIsNotNone(rect)
        self.assertTrue(frame.any())
        frame = canvas()
        rect = cam.draw_bars(frame, np.array([2.0, -1.0, 0.5, 0.0, 0.0, 0.0, 3.0]), 10, 10)  # out of range
        self.assertIsNotNone(rect)
        self.assertTrue(frame.any())

    def test_panel_size_is_stable(self):
        size = cam.bar_panel_size(640, 480)
        self.assertEqual(size, (242, 130))


class FitTextTests(unittest.TestCase):
    def test_scale_shrinks_to_fit(self):
        text = "FER+ (pretrained) | faces: 1 | 30.0 fps | smoothing 0.70 | REC"
        full = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        self.assertEqual(cam.fit_text_scale(text, full), 0.5)          # already fits
        small = cam.fit_text_scale(text, 300)
        self.assertLess(small, 0.5)
        self.assertLessEqual(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, small, 1)[0][0], 300)
        self.assertGreaterEqual(cam.fit_text_scale("x" * 500, 50), 0.25)  # never unreadably small


class AnnotateTests(unittest.TestCase):
    def test_photo_case_with_emoji_and_bars(self):
        frame = canvas(512, 512, shade=70)
        probs = probs_of(happy=0.01, sad=0.05, neutral=0.94)
        track = Track(1, np.array([207, 182, 145, 206], float), probs)
        cam.annotate(frame, [track], show_bars=True, show_emoji=True)
        neutral_px = int(np.all(frame == COLORS["neutral"], axis=-1).sum())
        face_px = int(np.all(frame == FACE_BGR, axis=-1).sum())
        self.assertGreater(neutral_px, 100)   # neutral box + neutral bar
        self.assertGreater(face_px, 100)      # the emoji sticker

    def test_emoji_toggle_changes_pixels(self):
        probs = probs_of(happy=0.9, sad=0.05, neutral=0.05)
        track = Track(1, np.array([100, 100, 120, 120], float), probs)
        a, b = canvas(), canvas()
        cam.annotate(a, [track], show_bars=False, show_emoji=False)
        cam.annotate(b, [track], show_bars=False, show_emoji=True)
        self.assertFalse(np.array_equal(a, b))
        self.assertGreater(int(np.all(b == FACE_BGR, axis=-1).sum()), 50)
        self.assertEqual(int(np.all(a == FACE_BGR, axis=-1).sum()), 0)

    def test_no_bars_leaves_chart_off(self):
        probs = probs_of(neutral=1.0)
        track = Track(1, np.array([100, 100, 120, 120], float), probs)
        with_bars, without = canvas(), canvas()
        cam.annotate(with_bars, [track], True, False)
        cam.annotate(without, [track], False, False)
        self.assertGreater(int(np.all(with_bars == COLORS["neutral"], axis=-1).sum()),
                           int(np.all(without == COLORS["neutral"], axis=-1).sum()))

    def test_edge_faces_and_tiny_frames_do_not_crash(self):
        probs = probs_of(angry=0.2, happy=0.8)
        for w, h, box in ((640, 480, (-30, -20, 120, 120)), (640, 480, (600, 440, 120, 120)),
                          (320, 240, (0, 0, 320, 240)), (100, 100, (5, 5, 60, 60)), (70, 70, (10, 10, 40, 40))):
            frame = canvas(h, w)
            for show_bars in (True, False):
                for show_emoji in (True, False):
                    out = frame.copy()
                    track = Track(1, np.array(box, float), probs)
                    cam.annotate(out, [track], show_bars, show_emoji)
                    self.assertEqual(out.shape, frame.shape)

    def test_process_skips_boxes_outside_the_frame(self):
        class Detector:
            def detect(self, frame, gray):
                return [(1000, 1000, 50, 50), (40, 40, 100, 100)]

        class Model:
            name = "fake"
            calls = 0

            def predict(self, face_gray):
                Model.calls += 1
                return probs_of(happy=1.0)

        from face_tracker import FaceTracker
        frame = canvas(240, 320)
        model = Model()
        tracks = cam.process(frame, Detector(), model, FaceTracker(smoothing=0.0), False, False)
        self.assertEqual(Model.calls, 1)
        self.assertEqual(len(tracks), 1)


class EmojiTests(unittest.TestCase):
    def test_every_emotion_draws_at_many_sizes(self):
        for emo in EMOTIONS:
            for r in (7, 12, 24, 40, 64):
                frame = np.zeros((240, 240, 3), np.uint8)
                draw_emoji(frame, 120, 120, r, emo)
                self.assertTrue(frame.any(), (emo, r))
                if r >= 24:
                    self.assertGreater(int(np.all(frame == FACE_BGR, axis=-1).sum()), 50, (emo, r))
                    self.assertTrue(np.array_equal(frame[120, 120], FACE_BGR))

    def test_emotions_look_different(self):
        pics = {}
        for emo in EMOTIONS:
            frame = np.zeros((160, 160, 3), np.uint8)
            draw_emoji(frame, 80, 80, 50, emo)
            pics[emo] = frame
        for i, a in enumerate(EMOTIONS):
            for b in EMOTIONS[i + 1:]:
                self.assertFalse(np.array_equal(pics[a], pics[b]), (a, b))

    def test_tiny_or_unknown_emoji_is_ignored(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        draw_emoji(frame, 40, 40, 6, "happy")
        draw_emoji(frame, 40, 40, 30, "bored")
        self.assertFalse(frame.any())

    def test_badge_stays_inside_the_frame(self):
        for w, h, box in ((640, 480, (100, 100, 120, 120)), (640, 480, (600, 430, 120, 140)),
                          (640, 480, (0, 0, 60, 60)), (200, 150, (150, 100, 100, 100))):
            frame = canvas(h, w)
            rect = draw_emoji_badge(frame, box, "surprised")
            self.assertIsNotNone(rect)
            x0, y0, x1, y1 = rect
            self.assertTrue(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (w, h, box, rect))
            self.assertGreater(int(np.all(frame == FACE_BGR, axis=-1).sum()), 20)

    def test_badge_too_small_frame(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        self.assertIsNone(draw_emoji_badge(frame, (0, 0, 10, 10), "happy"))
        self.assertFalse(frame.any())


class HelpTests(unittest.TestCase):
    def test_help_panel(self):
        frame = canvas()
        rect = cam.draw_help(frame)
        self.assertIsNotNone(rect)
        x0, y0, x1, y1 = rect
        self.assertTrue(0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480)
        self.assertEqual(y0, 10)
        self.assertTrue(frame.any())

    def test_help_can_start_below_the_game_panel(self):
        frame = canvas()
        rect = cam.draw_help(frame, top=110)
        self.assertIsNotNone(rect)
        self.assertEqual(rect[1], 110)
        self.assertLessEqual(rect[3], 480)
        # a top that would push the panel off screen is pulled back inside
        rect = cam.draw_help(canvas(), top=999)
        self.assertLessEqual(rect[3], 480)

    def test_help_skipped_on_tiny_frames(self):
        frame = np.zeros((120, 200, 3), np.uint8)
        self.assertIsNone(cam.draw_help(frame))
        self.assertFalse(frame.any())


if __name__ == "__main__":
    unittest.main()
