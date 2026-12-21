"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _kmeans_once(X, k, seed, iters):
    """单次随机初始化（随机选 k 个样本作初始质心）的 Lloyd 迭代。"""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = None
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        # 首轮 labels 为 None, 不能拿全零数组做收敛判断, 否则全落入簇 0 时会提前退出
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
            # 空簇保持原质心, 不产生 NaN
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia


def kmeans(X, k, seed=42, iters=100, n_init=1):
    """标准 K-Means(Lloyd): 随机选点初始化 + 最近质心分配 + 质心更新。

    n_init > 1 时做多次随机初始化, 取簇内平方和 inertia 最小的一次,
    用于降低随机初始化带来的结果波动（第 s 次使用 seed + s）。
    """
    X = np.asarray(X, dtype=np.float64)
    if not 1 <= k <= len(X):
        raise ValueError(f"k={k} 必须位于 [1, {len(X)}]")
    best = None
    for s in range(max(1, n_init)):
        res = _kmeans_once(X, k, seed + s, iters)
        if best is None or res[2] < best[2]:
            best = res
    return best


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    if len(set(labels.tolist())) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            # 单点簇: 轮廓系数按惯例记为 0
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels.tolist()) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, n_init=1):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。每个 k 只训练一次。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed, n_init=n_init)
        out.append((k, silhouette(X, labels), inertia))
    return out
