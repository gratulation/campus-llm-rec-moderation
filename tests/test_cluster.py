"""K-Means 与轮廓系数单元测试。运行: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import cluster as CL  # noqa: E402


class TestKMeans(unittest.TestCase):
    def test_recovers_separated_blobs(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(c, 0.1, (20, 2)) for c in (0, 5, 10)])
        labels, C, inertia = CL.kmeans(X, 3, seed=1, n_init=5)
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertLess(inertia, 2.0)
        self.assertTrue(np.isfinite(C).all())

    def test_silhouette_bounds_and_singletons(self):
        X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [50.0, 50.0]])
        labels = np.array([0, 0, 1, 1, 2])
        s = CL.silhouette(X, labels)
        self.assertGreater(s, 0.75)
        self.assertLessEqual(s, 1.0)
        # 单点簇按惯例记 0, 不应出现 NaN
        self.assertTrue(np.isfinite(CL.silhouette(X, np.array([0, 0, 1, 1, 1]))))

    def test_n_init_deterministic_and_choose_k_single_training(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 4))
        a = CL.kmeans(X, 3, seed=7, n_init=1)
        b = CL.kmeans(X, 3, seed=7, n_init=1)
        self.assertTrue(np.array_equal(a[0], b[0]))
        best = CL.kmeans(X, 3, seed=7, n_init=5)
        self.assertLessEqual(best[2], a[2] + 1e-9)
        grid = CL.choose_k(X, ks=(2, 3), seed=7)
        again = CL.kmeans(X, 2, seed=7)
        self.assertAlmostEqual(grid[0][2], again[2], places=6)
        self.assertAlmostEqual(grid[0][1], CL.silhouette(X, again[0]), places=6)


if __name__ == "__main__":
    unittest.main()
