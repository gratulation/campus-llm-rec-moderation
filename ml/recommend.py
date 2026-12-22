"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min sum_(i,j) (R_ij - P_i.Q_j)^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为带权无向社交关系矩阵, alpha 控制社交正则强度。

    对 P_i 求偏导: dL/dP_i (社交项) = 2 * alpha * sum_j W_ij (P_i - P_j),
    梯度下降必须减去该方向; 基线代码写成了 "+=", 实际在做梯度上升, 会把好友向量推远。
    当 D_i = sum_j W_ij > 0 时执行:
        P_i <- P_i - lr * 2 * alpha * sum_j W_ij (P_i - P_j)
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.5, seed=42,
                 record_history=False):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.record_history = record_history

    def _train_rmse(self, R, obs):
        if len(obs[0]) == 0:
            return 0.0
        pred = (self.P_[obs[0]] * self.Q_[obs[1]]).sum(axis=1)
        return float(np.sqrt(np.mean((R[obs] - pred) ** 2)))

    def _social_penalty(self, W, sum_w):
        """加权社交距离: sum_ij W_ij ||P_i - P_j||^2 / (2*sum W), 越小说明好友向量越近。"""
        if sum_w <= 0:
            return 0.0
        diff = self.P_[:, None, :] - self.P_[None, :, :]
        return float((W[:, :, None] * diff ** 2).sum() / (2.0 * sum_w))

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        W = np.asarray(W, dtype=np.float64)
        D = W.sum(axis=1)
        obs = np.where(R > 0)
        self.history_ = []
        for ep in range(self.epochs):
            if self.record_history:
                self.history_.append({"epoch": ep,
                                      "train_rmse": round(self._train_rmse(R, obs), 5),
                                      "social_penalty": round(self._social_penalty(W, float(W.sum())), 5)})
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则: 梯度下降, 让关系紧密的用户向量彼此靠近(减去梯度方向)
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] -= self.lr * 2.0 * self.alpha * diff
        if self.record_history:
            self.history_.append({"epoch": self.epochs,
                                  "train_rmse": round(self._train_rmse(R, obs), 5),
                                  "social_penalty": round(self._social_penalty(W, float(W.sum())), 5)})
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T

    def social_consistency(self, W):
        """诊断指标: 有边用户对的平均余弦相似度、随机用户对的平均余弦相似度与加权社交距离。"""
        W = np.asarray(W, dtype=np.float64)
        norm = np.linalg.norm(self.P_, axis=1, keepdims=True) + 1e-12
        Pn = self.P_ / norm
        C = Pn @ Pn.T
        iu = np.triu_indices_from(W, k=1)
        mask = W[iu] > 0
        w = W[iu][mask]
        edge_cos = float((C[iu][mask] * w).sum() / max(w.sum(), 1e-12))
        rand_cos = float(C[iu][~mask].mean())
        return {"edge_cos": round(edge_cos, 4), "random_cos": round(rand_cos, 4),
                "social_penalty": round(self._social_penalty(W, float(W.sum())), 5)}



def hybrid_scores(S_social, S_item, lam=0.75, R_train=None, min_inter=3):
    """冷启动改进: 社交正则矩阵分解分与物品邻域(ItemKNN)分做行内 min-max 归一化后融合。

    - 常规用户: score = norm(S_social) + lam * norm(S_item)，兼顾社交群体偏好与物品共现信号。
    - 若传入 R_train: 对训练交互数 < min_inter 的冷启动用户直接回退到 ItemKNN 排序
      （稀疏用户上 ItemKNN 更稳，实验显示其冷启动 P@10 已接近评测口径的期望上限）。
    行内 min-max 归一化不改变单个用户内部的排序单调性，也不需要额外训练。
    """
    def _mm(S):
        S = np.asarray(S, dtype=np.float64)
        lo = S.min(axis=1, keepdims=True)
        hi = S.max(axis=1, keepdims=True)
        return (S - lo) / (hi - lo + 1e-12)

    S = _mm(S_social) + lam * _mm(S_item)
    if R_train is not None:
        cold = (np.asarray(R_train) > 0).sum(axis=1) < min_inter
        if cold.any():
            S[cold] = _mm(S_item)[cold]
    return S


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))