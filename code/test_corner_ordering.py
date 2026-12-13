"""Unit tests for corner_ordering.py on the real ground-truth corners of all 2,078 images.

Run from the repo root:
    cd code && python -m unittest -v test_corner_ordering
"""
import json
import unittest
from pathlib import Path

import numpy as np

from corner_ordering import CONTRACT_ORDER, CORNER_CLASSES, order_corners

GT_FILE = Path(__file__).resolve().parents[1] / "data" / "corners_gt.json"  # 1280 px coordinates
SIZE = (1280, 1280)


def load_gt():
    gt = json.loads(GT_FILE.read_text())
    out = []
    for name, k in gt.items():
        pts = np.array([k[n] for n in CORNER_CLASSES], dtype=float)  # class order 0..3
        out.append((name, pts, pts[CONTRACT_ORDER]))                  # expected TL, TR, BR, BL
    return out


class TestCornerOrdering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = load_gt()

    def test_01_all_images_correct_labels(self):
        rng = np.random.default_rng(0)
        for name, pts, exp in self.gt:
            p = rng.permutation(4)
            r = order_corners(pts[p], np.arange(4)[p], rng.uniform(0.5, 1, 4), image_size=SIZE)
            self.assertEqual(r["status"], "ok", name)
            self.assertTrue(r["orientation_from_labels"])
            self.assertEqual(r["label_agreement"], 4)
            np.testing.assert_allclose(r["corners"], exp, err_msg=name)

    def test_02_one_wrong_label_is_outvoted(self):
        rng = np.random.default_rng(1)
        for name, pts, exp in self.gt:
            cls = np.arange(4)
            i = rng.integers(4)
            cls[i] = (cls[i] + rng.integers(1, 4)) % 4
            p = rng.permutation(4)
            r = order_corners(pts[p], cls[p], np.ones(4), image_size=SIZE)
            self.assertEqual(r["status"], "ok", name)
            np.testing.assert_allclose(r["corners"], exp, err_msg=name)

    def test_03_no_labels_never_mirrors(self):
        for name, pts, exp in self.gt[:300]:
            r = order_corners(pts[::-1], None, None, image_size=SIZE)
            self.assertEqual(r["status"], "ok", name)
            self.assertFalse(r["orientation_from_labels"])
            got = np.array(r["corners"])
            self.assertTrue(any(np.allclose(got, np.roll(exp, k, axis=0)) for k in range(4)), name)

    def test_04_duplicate_and_false_positive(self):
        rng = np.random.default_rng(2)
        for name, pts, exp in self.gt[:300]:
            p = np.vstack([pts, pts[0] + rng.normal(0, 2, 2), [640, 10]])
            c = np.array([0, 1, 2, 3, 0, 1])
            conf = np.array([0.9, 0.9, 0.9, 0.9, 0.6, 0.2])
            r = order_corners(p, c, conf, image_size=SIZE)
            self.assertEqual(r["status"], "ok", name)
            np.testing.assert_allclose(r["corners"], exp, err_msg=name)

    def test_05_rejections(self):
        r = order_corners([[0, 0], [10, 0], [10, 10]], [0, 1, 3], image_size=SIZE)
        self.assertEqual(r["status"], "rejected")
        r = order_corners([[100, 100], [102, 101], [900, 100], [900, 900]], [0, 0, 1, 3], image_size=SIZE)
        self.assertEqual(r["status"], "rejected")
        self.assertIn("3 distinct", r["reason"])
        r = order_corners([[100, 100], [400, 400], [700, 700], [1000, 1000]], None, image_size=SIZE)
        self.assertEqual(r["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
