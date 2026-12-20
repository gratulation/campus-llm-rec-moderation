"""有监督算法单元测试: 数值梯度校验与基本收敛性。运行: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import supervised as SV  # noqa: E402


def _loss(X, y, w, b, l2):
    P = SV._softmax(X @ w + b)
    Y = SV._onehot(y, P.shape[1])
    return -(Y * np.log(P + 1e-12)).sum(axis=1).mean() + 0.5 * l2 * (w ** 2).sum()


class TestLogRegGradient(unittest.TestCase):
    def test_update_matches_mean_loss_gradient(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 5))
        y = rng.integers(0, 3, size=12)
        l2, lr = 0.02, 0.1
        model = SV.LogisticRegression(lr=lr, epochs=1, l2=l2)
        # 手工设置初始参数, 只跑一轮更新
        model.w_ = np.zeros((5, 3))
        model.b_ = np.zeros(3)
        P = SV._softmax(X @ model.w_ + model.b_)
        Y = SV._onehot(y, 3)
        err = P - Y
        gw = X.T @ err / len(X) + l2 * model.w_
        gb = err.mean(axis=0)
        w1, b1 = model.w_ - lr * gw, model.b_ - lr * gb

        fitted = SV.LogisticRegression(lr=lr, epochs=1, l2=l2).fit(X, y)
        np.testing.assert_allclose(fitted.w_, w1, atol=1e-10)
        np.testing.assert_allclose(fitted.b_, b1, atol=1e-10)

        # 有限差分校验解析梯度
        eps = 1e-6
        for i, j in [(0, 0), (2, 1), (4, 2)]:
            num = (_loss(X, y, model.w_ + eps * np.eye(5)[[i]].T @ np.eye(3)[[j]], model.b_, l2)
                   - _loss(X, y, model.w_ - eps * np.eye(5)[[i]].T @ np.eye(3)[[j]], model.b_, l2)) / (2 * eps)
            self.assertAlmostEqual(num, gw[i, j], places=5)

    def test_loss_decreases_and_fits_toy_data(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(0, 1, (20, 4)) + c for c in (0, 3, 6)])
        y = np.repeat([0, 1, 2], 20)
        model = SV.LogisticRegression(lr=1.0, epochs=200, l2=1e-4, record_history=True).fit(X, y)
        self.assertEqual(len(model.loss_history_), 200)
        self.assertGreater(model.loss_history_[0], model.loss_history_[-1])
        self.assertGreater((model.predict(X) == y).mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
