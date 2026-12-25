import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from compare_models import (accuracy, confusion_matrix, format_markdown, macro_f1, per_class_recall,
                            predict_all, score, to_emotion_index)
from emotion_model import EMOTIONS
from fer2013_data import LABELS


class MetricTests(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(accuracy([0, 1, 2], [0, 2, 2]), 2 / 3)
        self.assertEqual(accuracy([], []), 0.0)
        self.assertEqual(accuracy([1, 1, 1], [1, 1, 1]), 1.0)

    def test_confusion_matrix_and_recall(self):
        cm = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
        self.assertEqual(int(cm[0, 0]), 1)
        self.assertEqual(int(cm[0, 1]), 1)
        self.assertEqual(int(cm[1, 1]), 1)
        self.assertEqual(int(cm[2, 2]), 1)
        self.assertEqual(int(cm.sum()), 4)
        np.testing.assert_allclose(per_class_recall(cm), [0.5, 1.0, 1.0])
        recall_zero = per_class_recall(confusion_matrix([0, 1], [0, 1], 3))
        np.testing.assert_allclose(recall_zero, [1.0, 1.0, 0.0])  # absent class does not divide by zero

    def test_macro_f1_known_values(self):
        self.assertAlmostEqual(macro_f1([0, 0, 1, 1], [0, 1, 1, 1], 2), (2 / 3 + 0.8) / 2)
        self.assertAlmostEqual(macro_f1([0, 1], [0, 0], 2), (2 / 3 + 0.0) / 2)
        self.assertAlmostEqual(macro_f1([0, 2, 2, 4], [0, 2, 2, 4], 5), 1.0)
        self.assertEqual(macro_f1([], [], 3), 0.0)
        # classes that never appear are left out of the mean
        self.assertAlmostEqual(macro_f1([0, 0], [0, 0], 7), 1.0)

    def test_score_dict(self):
        s = score([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertAlmostEqual(s["accuracy"], 0.75)
        self.assertEqual(len(s["recall"]), 2)
        self.assertEqual(s["confusion"].shape, (2, 2))

    def test_label_order_mapping(self):
        # FER-2013 loader order: angry, disgust, fear, happy, neutral, sad, surprised
        self.assertEqual(to_emotion_index(list(range(7))).tolist(), [2, 5, 4, 0, 6, 1, 3])
        for i, name in enumerate(LABELS):
            self.assertEqual(EMOTIONS[int(to_emotion_index([i])[0])], name)

    def test_predict_all_uses_the_model(self):
        class FakeModel:
            def predict(self, img):
                p = np.zeros(len(EMOTIONS))
                p[0 if float(img.mean()) < 128 else 3] = 1.0
                return p

        images = np.stack([np.zeros((48, 48), np.uint8), np.full((48, 48), 255, np.uint8)])
        np.testing.assert_array_equal(predict_all(FakeModel(), images), [0, 3])

    def test_format_markdown(self):
        r1 = score([0, 0, 1, 1], [0, 1, 1, 1])
        r1["model"] = "FER+ (pretrained)"
        r2 = score([0, 0, 1, 1], [0, 0, 1, 1])
        r2["model"] = "custom (x.onnx)"
        md = format_markdown([r1, r2], 4)
        self.assertIn("Scores on 4 FER-2013 test faces.", md)
        self.assertIn("| FER+ (pretrained) | 75.0% | 0.733 |", md)
        self.assertIn("| custom (x.onnx) | 100.0% | 1.000 |", md)
        self.assertIn("| happy | 50.0% | 100.0% |", md)
        self.assertIn("| sad | 100.0% | 100.0% |", md)


if __name__ == "__main__":
    unittest.main()
