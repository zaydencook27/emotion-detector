import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from face_tracker import FaceTracker, iou

HAPPY = np.array([1, 0, 0, 0, 0, 0, 0.0])
SAD = np.array([0, 1, 0, 0, 0, 0, 0.0])
NEUTRAL = np.array([0, 0, 0, 0, 0, 0, 1.0])


class IouTests(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_boxes_apart(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 10, 10)), 0.0)

    def test_partial_overlap(self):
        # overlap 5x10 = 50, union 100 + 100 - 50 = 150
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)

    def test_empty_boxes(self):
        self.assertEqual(iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)


class TrackerTests(unittest.TestCase):
    def test_new_track_then_smooth(self):
        tr = FaceTracker(smoothing=0.5, box_smoothing=0.5)
        tracks = tr.update([(0, 0, 100, 100)], [HAPPY])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].id, 1)
        self.assertEqual(tracks[0].age, 1)

        tracks = tr.update([(2, 0, 100, 100)], [SAD])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].id, 1)  # same face, same id
        np.testing.assert_allclose(tracks[0].probs, 0.5 * HAPPY + 0.5 * SAD)
        np.testing.assert_allclose(tracks[0].box, [1, 0, 100, 100])
        self.assertEqual(tracks[0].age, 2)

    def test_two_faces_keep_their_identities(self):
        tr = FaceTracker(smoothing=0.0, box_smoothing=0.0)
        tr.update([(0, 0, 50, 50), (200, 200, 50, 50)], [HAPPY, NEUTRAL])
        # The faces come back in the opposite order next frame.
        tracks = tr.update([(200, 200, 50, 50), (0, 0, 50, 50)], [NEUTRAL, HAPPY])
        by_id = {t.id: t for t in tracks}
        self.assertEqual(set(by_id), {1, 2})
        np.testing.assert_allclose(by_id[1].probs, HAPPY)
        np.testing.assert_allclose(by_id[2].probs, NEUTRAL)

    def test_missed_face_is_forgotten_after_max_missed(self):
        tr = FaceTracker(smoothing=0.0, max_missed=2)
        tr.update([(0, 0, 50, 50)], [HAPPY])
        tr.update([], [])
        tr.update([], [])
        self.assertEqual(len(tr.tracks), 1)  # still remembered
        tr.update([], [])
        self.assertEqual(len(tr.tracks), 0)  # forgotten after 3 missed frames

    def test_face_lost_for_a_moment_gets_its_id_back(self):
        tr = FaceTracker(smoothing=0.0, max_missed=5)
        tr.update([(0, 0, 50, 50)], [HAPPY])
        tr.update([], [])  # age is 1, so the lost track is not shown yet
        tracks = tr.update([(0, 0, 50, 50)], [HAPPY])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].id, 1)
        self.assertEqual(tracks[0].missed, 0)

    def test_high_smoothing_keeps_the_old_label(self):
        tr = FaceTracker(smoothing=0.9)
        tr.update([(0, 0, 50, 50)], [HAPPY])
        t = tr.update([(0, 0, 50, 50)], [NEUTRAL])[0]
        self.assertGreater(t.probs[0], 0.85)
        self.assertLess(t.probs[6], 0.15)

    def test_zero_smoothing_takes_the_new_value(self):
        tr = FaceTracker(smoothing=0.0, box_smoothing=0.0)
        tr.update([(0, 0, 50, 50)], [HAPPY])
        t = tr.update([(5, 5, 50, 50)], [SAD])[0]
        np.testing.assert_allclose(t.probs, SAD)
        np.testing.assert_allclose(t.box, [5, 5, 50, 50])

    def test_new_face_gets_a_new_id(self):
        tr = FaceTracker(smoothing=0.0)
        tr.update([(0, 0, 50, 50)], [HAPPY])
        tracks = tr.update([(0, 0, 50, 50), (300, 300, 50, 50)], [HAPPY, SAD])
        ids = sorted(t.id for t in tracks)
        self.assertEqual(ids, [1, 2])


if __name__ == "__main__":
    unittest.main()
