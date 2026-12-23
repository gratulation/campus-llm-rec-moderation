"""数据集生成/加载与切分单元测试。运行: python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import common as C  # noqa: E402
import data as D  # noqa: E402


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = D.load_all(os.path.join(ROOT, "data"))

    def test_dataset_sizes(self):
        self.assertEqual(len(self.d["users"]), 320)
        self.assertEqual(len(self.d["items"]), 60)
        self.assertEqual(len(self.d["social"]), 971)
        self.assertEqual(len(self.d["inter"]), 5290)
        self.assertEqual(len(self.d["texts"]), 900)
        R = D.build_matrix(self.d["inter"], 320, 60)
        self.assertEqual(int(R.sum()), 5290)
        self.assertEqual(R.shape, (320, 60))

    def test_context_semantics(self):
        ctx, inter = self.d["context"], self.d["inter"]
        self.assertEqual(len(ctx), len(inter))
        for c, r in zip(ctx, inter[:400]):
            self.assertEqual(int(c["is_evening"]), int(int(c["hour"]) >= 18))
            ts = datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S")
            self.assertEqual(int(c["is_weekend"]), int(ts.weekday() >= 5))

    def test_label_noise_ratio_about_8_percent(self):
        b = sum(1 for t in self.d["texts"] if t["label_source"] == "groupB")
        self.assertAlmostEqual(b / 900, 0.0844, places=3)

    def test_stratified_split_disjoint_and_preserves_classes(self):
        y = np.array([0] * 50 + [1] * 40 + [2] * 10)
        tr, va, te = C.stratified_split(y, ratios=(0.6, 0.2, 0.2), seed=2026)
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(tr) + len(va) + len(te), len(y))
        for c in (0, 1, 2):
            self.assertTrue((y[tr] == c).any() and (y[va] == c).any() and (y[te] == c).any())

    def test_adjusted_rand_index_bounds(self):
        a = [0, 0, 1, 1, 2, 2]
        self.assertAlmostEqual(C.adjusted_rand_index(a, a), 1.0)
        self.assertLess(abs(C.adjusted_rand_index(a, [0, 1, 0, 1, 0, 1])), 0.2)


if __name__ == "__main__":
    unittest.main()
