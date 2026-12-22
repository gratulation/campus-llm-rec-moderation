"""推荐算法单元测试: SocialMF 社交正则方向与混合评分。运行: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import recommend as RC  # noqa: E402


def _toy(n=6, m=8, seed=0):
    rng = np.random.default_rng(seed)
    R = (rng.random((n, m)) < 0.5).astype(np.float32)
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            if (i // 2) == (j // 2):
                W[i, j] = W[j, i] = 1.0
    return R, W


class TestSocialMF(unittest.TestCase):
    def test_social_penalty_decreases_when_alpha_positive(self):
        R, W = _toy()
        model = RC.SocialMF(k=4, epochs=30, lr=0.02, lam=0.01, alpha=0.5,
                            seed=3, record_history=True).fit(R, W)
        h = model.history_
        self.assertLess(h[-1]["social_penalty"], h[0]["social_penalty"])
        fixed = model.social_consistency(W)
        self.assertGreater(fixed["edge_cos"], fixed["random_cos"])

    def test_social_penalty_lower_than_without_social_term(self):
        R, W = _toy()
        no_social = RC.SocialMF(k=4, epochs=30, lr=0.02, lam=0.01, alpha=0.0, seed=3).fit(R, W)
        fixed = RC.SocialMF(k=4, epochs=30, lr=0.02, lam=0.01, alpha=0.5, seed=3).fit(R, W)
        self.assertLess(fixed.social_consistency(W)["social_penalty"],
                        no_social.social_consistency(W)["social_penalty"])

    def test_hybrid_scores_shape_and_range(self):
        R, W = _toy()
        s1 = RC.SocialMF(k=4, epochs=10, seed=3).fit(R, W).score(R)
        s2 = RC.ItemKNN(topk=3).fit(R).score(R)
        S = RC.hybrid_scores(s1, s2, lam=0.75)
        self.assertEqual(S.shape, R.shape)
        self.assertGreaterEqual(S.min(), -1e-9)
        self.assertLessEqual(S.max(), 1.75 + 1e-6)
        # 仅取社交分时等价于行内 min-max 归一化, lam=0 不影响 ItemKNN 分量
        alone = RC.hybrid_scores(s1, s2, lam=0.0)
        self.assertAlmostEqual(float(alone.max(axis=1).min()), 1.0, places=6)
        self.assertGreaterEqual(float(alone.min()), -1e-9)
        # 传入 R_train 时, 冷启动用户(交互数<min_inter)排序应与 ItemKNN 完全一致
        R_train = np.zeros_like(R)
        R_train[0, 0] = 1.0  # 用户 0 仅 1 条交互 -> 冷启动
        R_train[1:, :] = R[1:]
        routed = RC.hybrid_scores(s1, s2, lam=0.75, R_train=R_train, min_inter=3)
        self.assertEqual(int(np.argmax(routed[0])), int(np.argmax(s2[0])))
        self.assertTrue(np.all(np.diff(routed[0][np.argsort(s2[0])]) >= -1e-12))


class TestRankingMetrics(unittest.TestCase):
    def test_precision_excludes_train_items(self):
        R_train = np.zeros((2, 4), dtype=np.float32)
        R_train[0, 0] = 1.0
        R_test = np.zeros((2, 4), dtype=np.float32)
        R_test[0, 1] = 1.0
        S = np.array([[9.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        # 用户 0 已交互物品 0 应被跳过, 第 1 名是物品 1, 命中 1 个 -> 1/(2*1)=0.5
        self.assertAlmostEqual(RC.precision_at_k(R_train, R_test, S, k=1), 0.5)


if __name__ == "__main__":
    unittest.main()
