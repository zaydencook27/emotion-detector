import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from emoji_draw import FACES
from emotion_model import EMOTIONS, FERPLUS_LABELS, EmotionModel, softmax


class SoftmaxTests(unittest.TestCase):
    def test_sums_to_one(self):
        p = softmax(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertTrue(np.all(p > 0))

    def test_is_stable_for_large_values(self):
        p = softmax(np.array([1000.0, 1001.0]))
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertGreater(p[1], p[0])

    def test_shift_does_not_change_result(self):
        x = np.array([0.2, -1.0, 3.5])
        np.testing.assert_allclose(softmax(x), softmax(x + 25.0))


class LabelTests(unittest.TestCase):
    def test_ferplus_labels_cover_our_emotions(self):
        self.assertEqual(len(FERPLUS_LABELS), 8)
        for emo in EMOTIONS:
            self.assertIn(emo, FERPLUS_LABELS)

    def test_text_faces_cover_our_emotions(self):
        self.assertEqual(set(FACES), set(EMOTIONS))


class CustomModelErrorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_missing_model_file(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            EmotionModel.custom(self.dir / "nope.onnx")
        self.assertIn("Can't find model file", str(ctx.exception))

    def test_missing_label_file(self):
        onnx = self.dir / "m.onnx"
        onnx.write_bytes(b"not a real model")
        with self.assertRaises(FileNotFoundError) as ctx:
            EmotionModel.custom(onnx)
        self.assertIn("label list", str(ctx.exception))

    def test_broken_label_file(self):
        onnx = self.dir / "m.onnx"
        onnx.write_bytes(b"x")
        meta = onnx.with_suffix(".json")
        for bad in ("{oops", "[]", '{"labels": 5}', '{"labels": ["happy", 3]}', '{"other": []}'):
            meta.write_text(bad)
            with self.assertRaises(ValueError) as ctx:
                EmotionModel.custom(onnx)
            self.assertIn("not a valid label file", str(ctx.exception))

    def test_incomplete_label_list(self):
        onnx = self.dir / "m.onnx"
        onnx.write_bytes(b"x")
        onnx.with_suffix(".json").write_text('{"labels": ["happy", "sad"]}')
        with self.assertRaises(ValueError) as ctx:
            EmotionModel.custom(onnx)
        self.assertIn("missing", str(ctx.exception))

    def test_corrupt_onnx_file(self):
        onnx = self.dir / "m.onnx"
        onnx.write_bytes(b"not a real model")
        onnx.with_suffix(".json").write_text('{"labels": ' + str(list(reversed(EMOTIONS))).replace("'", '"') + "}")
        with self.assertRaises(ValueError) as ctx:
            EmotionModel.custom(onnx)
        self.assertIn("couldn't load m.onnx as an ONNX model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
