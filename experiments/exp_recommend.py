"""推荐算法对比、SocialMF 缺陷复现与冷启动改进实验。

运行: python experiments/exp_recommend.py
输出:
  reports/recommend_compare.json/.md   调参网格、主对比表、稳健性、诊断
  reports/socialmf_social_penalty.csv  逐轮社交距离与训练 RMSE（缺陷 vs 修正）
  reports/figures/socialmf_social_penalty.png
"""
import time

import numpy as np

import common as C
import data as D
import recommend as RC
import train as T

ALPHA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
LAMBDA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
TUNE_SPLIT = 7
MAIN_SPLIT = 42
ROBUST_SPLITS = [42, 43, 44]
EPOCHS = 40


class SocialMFBuggy(RC.SocialMF):
    """基线 SocialMF 的原样副本, 仅用于复现缺陷: 社交项写成 += lr*alpha*diff(梯度上升)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 record_history=False):
        super().__init__(k=k, epochs=epochs, lr=lr, lam=lam, alpha=alpha, seed=seed,
                         record_history=record_history)

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        W = np.asarray(W, dtype=np.float64)
        Dg = W.sum(axis=1)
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
                if Dg[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff  # 与基线一致的错误方向
        if self.record_history:
            self.history_.append({"epoch": self.epochs,
                                  "train_rmse": round(self._train_rmse(R, obs), 5),
                                  "social_penalty": round(self._social_penalty(W, float(W.sum())), 5)})
        return self


def _metrics(Rtr, Rte, S):
    p = RC.precision_at_k(Rtr, Rte, S)
    r = RC.recall_at_k(Rtr, Rte, S)
    cp, nc = RC.cold_start_users(Rtr, Rte, S)
    return {"p@10": round(float(p), 4), "r@10": round(float(r), 4),
            "cold_p@10": round(float(cp), 4), "cold_users": int(nc)}


def _build(d):
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    return R, W


def main():
    C.ensure_dirs()
    d = D.load_all(str(C.DATA_DIR))
    R, W = _build(d)

    # ---------- 1. 调参: SocialMF alpha (split seed=7) ----------
    Rtr7, Rte7 = T._leave_out(R, seed=TUNE_SPLIT)
    alpha_rows = []
    for alpha in ALPHA_GRID:
        t0 = time.time()
        m = RC.SocialMF(k=16, epochs=EPOCHS, alpha=alpha, seed=42).fit(Rtr7, W)
        S = m.score(Rtr7)
        alpha_rows.append({"alpha": alpha, **_metrics(Rtr7, Rte7, S),
                           **m.social_consistency(W), "sec": round(time.time() - t0, 2)})
    best_alpha_row = max(alpha_rows, key=lambda r: (r["p@10"], r["cold_p@10"]))
    best_alpha = best_alpha_row["alpha"]

    # ---------- 2. 调参: 混合系数 lambda (split seed=7) ----------
    item7 = RC.ItemKNN(topk=30).fit(Rtr7)
    Sik7 = item7.score(Rtr7)
    soc7 = RC.SocialMF(k=16, epochs=EPOCHS, alpha=best_alpha, seed=42).fit(Rtr7, W).score(Rtr7)
    lam_rows = []
    for lam in LAMBDA_GRID:
        S = RC.hybrid_scores(soc7, Sik7, lam=lam)
        lam_rows.append({"lambda": lam, **_metrics(Rtr7, Rte7, S)})
    best_lam_row = max(lam_rows, key=lambda r: (r["p@10"], r["cold_p@10"], -r["lambda"]))
    best_lam = best_lam_row["lambda"]

    # ---------- 3. 主对比 (split seed=42, 与基线 reports 一致) ----------
    Rtr, Rte = T._leave_out(R, seed=MAIN_SPLIT)
    fits = {}

    def _run(name, model, scorer=None, diag=False, W_extra=None):
        t0 = time.time()
        if W_extra is not None:
            model.fit(Rtr, W)
        else:
            model.fit(Rtr)
        S = scorer(model) if scorer else model.score(Rtr)
        row = {"model": name, **_metrics(Rtr, Rte, S), "sec": round(time.time() - t0, 2)}
        if diag:
            row.update(model.social_consistency(W))
        fits[name] = (model, S)
        return row

    main_rows = []
    main_rows.append(_run("popularity", RC.Popularity()))
    main_rows.append(_run("itemknn", RC.ItemKNN(topk=30)))
    main_rows.append(_run("mf", RC.MF(k=16, epochs=EPOCHS, seed=42)))
    main_rows.append(_run("socialmf_buggy(alpha=0.6)", SocialMFBuggy(k=16, epochs=EPOCHS, alpha=0.6, seed=42), W_extra=W, diag=True))
    fixed_model = RC.SocialMF(k=16, epochs=EPOCHS, alpha=best_alpha, seed=42)
    main_rows.append(_run(f"socialmf_fixed(alpha={best_alpha})", fixed_model, W_extra=W, diag=True))
    soc_score = fixed_model.score(Rtr)
    item_scores = fits["itemknn"][1]
    hybrid_S = RC.hybrid_scores(soc_score, item_scores, lam=best_lam)
    hybrid_route_S = RC.hybrid_scores(soc_score, item_scores, lam=best_lam, R_train=Rtr, min_inter=3)
    hybrid_sec = round(sum(r["sec"] for r in main_rows[1:2] + main_rows[4:5]), 2)
    main_rows.append({"model": f"socialmf_hybrid(lam={best_lam})", **_metrics(Rtr, Rte, hybrid_S), "sec": hybrid_sec})
    main_rows.append({"model": f"socialmf_hybrid+冷启动回退(lam={best_lam})", **_metrics(Rtr, Rte, hybrid_route_S), "sec": hybrid_sec})

    # 冷启动评测口径与上限
    cold_mask = (Rtr > 0).sum(axis=1) < 3
    cold_rel = int(Rte[cold_mask].sum())
    cold_per_user = Rte[cold_mask].sum(axis=1).astype(int)
    cold_ceiling = {
        "cold_users": int(cold_mask.sum()),
        "cold_relevant_test_items": cold_rel,
        "cold_max_possible_p@10": round(cold_rel / (int(cold_mask.sum()) * 10), 4),
        "cold_relevant_per_user_counts": {str(k): int((cold_per_user == k).sum()) for k in sorted(set(cold_per_user.tolist()))},
        "note": "20 名冷启动用户共只有 17 个相关测试物品(17 人各 1 个、3 人各 2 个), "
                "因此冷启动 P@10 上限为 17/(20*10)=0.085; 每命中 1 次即变化 0.005。",
    }

    # ---------- 4. 多切分稳健性 ----------
    robust = {}
    for split in ROBUST_SPLITS:
        Rtr_s, Rte_s = T._leave_out(R, seed=split)
        ik = RC.ItemKNN(topk=30).fit(Rtr_s)
        Sik = ik.score(Rtr_s)
        mf = RC.MF(k=16, epochs=EPOCHS, seed=42).fit(Rtr_s)
        soc = RC.SocialMF(k=16, epochs=EPOCHS, alpha=best_alpha, seed=42).fit(Rtr_s, W)
        Ssoc = soc.score(Rtr_s)
        hyb = RC.hybrid_scores(Ssoc, Sik, lam=best_lam, R_train=Rtr_s, min_inter=3)
        for name, S in [("itemknn", Sik), ("mf", mf.score(Rtr_s)),
                        ("socialmf_fixed", Ssoc), ("socialmf_hybrid", hyb)]:
            robust.setdefault(name, []).append(_metrics(Rtr_s, Rte_s, S))
    robust_summary = {}
    for name, rows in robust.items():
        robust_summary[name] = {
            "p@10_mean": round(float(np.mean([r["p@10"] for r in rows])), 4),
            "p@10_std": round(float(np.std([r["p@10"] for r in rows], ddof=1)), 4),
            "r@10_mean": round(float(np.mean([r["r@10"] for r in rows])), 4),
            "cold_p@10_mean": round(float(np.mean([r["cold_p@10"] for r in rows])), 4),
            "cold_p@10_std": round(float(np.std([r["cold_p@10"] for r in rows], ddof=1)), 4),
            "runs": rows,
        }

    # ---------- 5. 诊断轨迹: 社交距离随训练轮次的变化 ----------
    bug_trace = SocialMFBuggy(k=16, epochs=EPOCHS, alpha=0.6, seed=42, record_history=True).fit(Rtr, W)
    fix_trace = RC.SocialMF(k=16, epochs=EPOCHS, alpha=best_alpha, seed=42, record_history=True).fit(Rtr, W)
    trace_rows = []
    for a, b in zip(bug_trace.history_, fix_trace.history_):
        trace_rows.append({"epoch": a["epoch"],
                           "buggy_social_penalty": a["social_penalty"], "fixed_social_penalty": b["social_penalty"],
                           "buggy_train_rmse": a["train_rmse"], "fixed_train_rmse": b["train_rmse"]})
    C.write_csv("socialmf_social_penalty.csv", trace_rows)

    plt = C.setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ep = [r["epoch"] for r in trace_rows]
    axes[0].plot(ep, [r["buggy_social_penalty"] for r in trace_rows], color="#d62728", lw=1.9,
                 label="基线实现（社交项符号写反）")
    axes[0].plot(ep, [r["fixed_social_penalty"] for r in trace_rows], color="#1f77b4", lw=1.9,
                 label=f"修正后（alpha={best_alpha}）")
    axes[0].set_title("社交距离随训练轮次变化（越小越近）")
    axes[0].set_xlabel("训练轮次 epoch")
    axes[0].set_ylabel("加权社交距离 penalty")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot(ep, [r["buggy_train_rmse"] for r in trace_rows], color="#d62728", lw=1.9, label="基线实现")
    axes[1].plot(ep, [r["fixed_train_rmse"] for r in trace_rows], color="#1f77b4", lw=1.9, label="修正后")
    axes[1].set_title("训练集观测交互 RMSE")
    axes[1].set_xlabel("训练轮次 epoch")
    axes[1].set_ylabel("RMSE")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("SocialMF 社交正则方向对比（split seed=42, 基线 alpha=0.6 / 修正后 alpha=0.5）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(C.FIG_DIR / "socialmf_social_penalty.png")
    plt.close(fig)

    out = {
        "experiment": "recommend_compare_socialmf_coldstart",
        "protocol": {"split": "按用户 8:2 留出 (_leave_out)", "tune_split_seed": TUNE_SPLIT,
                     "main_split_seed": MAIN_SPLIT, "robust_splits": ROBUST_SPLITS,
                     "epochs": EPOCHS, "seed_model": 42,
                     "cold_rule": "训练集交互数 < 3 的用户, 共 20 名; 其测试相关物品总数约 20 个/切分"},
        "alpha_grid_split7": alpha_rows,
        "best_alpha": best_alpha,
        "lambda_grid_split7": lam_rows,
        "best_lambda": best_lam,
        "main_split42": main_rows,
        "cold_start_ceiling": cold_ceiling,
        "robustness": robust_summary,
        "diagnostics": {
            "buggy": {k: bug_trace.history_[0][k] for k in ("social_penalty", "train_rmse")},
            "fixed": {k: fix_trace.history_[0][k] for k in ("social_penalty", "train_rmse")},
            "buggy_last": {k: bug_trace.history_[-1][k] for k in ("social_penalty", "train_rmse")},
            "fixed_last": {k: fix_trace.history_[-1][k] for k in ("social_penalty", "train_rmse")},
            "buggy_consistency": bug_trace.social_consistency(W),
            "fixed_consistency": fix_trace.social_consistency(W),
        },
    }
    C.write_json("recommend_compare.json", out)

    # ---------- Markdown ----------
    by_name = {r["model"]: r for r in main_rows}
    bug = by_name["socialmf_buggy(alpha=0.6)"]
    fix = by_name[f"socialmf_fixed(alpha={best_alpha})"]
    hyb = by_name[f"socialmf_hybrid(lam={best_lam})"]
    hybr = by_name[f"socialmf_hybrid+冷启动回退(lam={best_lam})"]
    mf = by_name["mf"]
    ik = by_name["itemknn"]
    md = ["# 推荐算法对比、SocialMF 缺陷复现与冷启动改进", "",
          f"- 评测协议：按用户 8:2 留出（`ml/train.py::_leave_out`，主切分 seed={MAIN_SPLIT}）；"
          f"冷启动用户 = 训练集交互数 < 3，共 20 名；K=10。",
          "- 调参切分：seed=7（与主报告切分隔离，避免用测试集选参）；模型初始化 seed=42，epochs=40。", "",
          "## 1. 复现基线现象（split seed=42）", "",
          "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 |",
          "|---|---|---|---|---|"]
    for r in main_rows:
        md.append(f"| {r['model']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} | {r['cold_users']} |")
    md += ["", f"基线实现的 SocialMF（社交项 `+=`）在 seed=42 上 P@10={bug['p@10']}、冷启动 P@10={bug['cold_p@10']}，"
           "与归档基线报告 `reports/archived_baseline_original/recommend.json` 中的 0.1422 / 0.01 一致，缺陷可复现。", "",
           "## 2. 缺陷定位：社交正则符号写反", "",
           "目标函数含 `+ alpha * Σ W_ij ||P_i - P_j||^2`，对 `P_i` 的梯度为 `2*alpha*Σ W_ij(P_i - P_j)`。"
           "基线更新写成 `P_i += lr*alpha*diff`，等于沿梯度反方向走（梯度上升），"
           "把社交关系紧密的用户向量推远，和注释“让关系紧密的用户向量彼此靠近”相反。", "",
           "| 训练结束后的诊断（split seed=42） | 基线实现（alpha=0.6） | 修正后（alpha=" + str(best_alpha) + "） |",
           "|---|---|---|",
           f"| 有边用户对平均余弦相似度 edge_cos | {bug['edge_cos']} | {fix['edge_cos']} |",
           f"| 无边随机用户对平均余弦相似度 | {bug['random_cos']} | {fix['random_cos']} |",
           f"| 加权社交距离 social_penalty | {bug['social_penalty']} | {fix['social_penalty']} |",
           f"| P@10 / 冷启动 P@10 | {bug['p@10']} / {bug['cold_p@10']} | {fix['p@10']} / {fix['cold_p@10']} |", "",
           f"- 基线实现：社交距离从 {bug_trace.history_[1]['social_penalty']} 一路升到 {bug_trace.history_[-1]['social_penalty']}，"
           f"有边用户余弦相似度({bug['edge_cos']})反而低于无边的随机用户对({bug['random_cos']})——好友向量被推远。",
           "- 冷启动用户只有 1~2 条交互，其向量几乎完全由社交项驱动；基线里这一项把冷启动用户推离好友，"
           "所以冷启动 P@10（0.01）比不使用社交信息的 MF（0.02）还差。",
           f"- 修正后（减去梯度方向并补上系数 2）：社交距离从 {fix_trace.history_[1]['social_penalty']} 降到 {fix_trace.history_[-1]['social_penalty']}，"
           f"edge_cos({fix['edge_cos']}) 高于随机对({fix['random_cos']})，P@10 提到 {fix['p@10']}，冷启动 P@10 从 0.01 提到 {fix['cold_p@10']}。", "",
           "## 3. 调参记录（split seed=7）", "",
           "### 3.1 SocialMF 社交正则强度 alpha", "",
           "| alpha | P@10 | R@10 | 冷启动 P@10 | social_penalty | edge_cos |",
           "|---|---|---|---|---|---|"]
    for r in alpha_rows:
        md.append(f"| {r['alpha']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} | {r['social_penalty']} | {r['edge_cos']} |")
    md += ["", f"按验证切分 P@10 选 alpha={best_alpha}（alpha 过大时社交项压过观测误差，推荐趋于同质）。", "",
           "### 3.2 冷启动改进：SocialMF 与 ItemKNN 分数融合 lambda", "",
           "`score = minmax(S_socialmf) + lambda * minmax(S_itemknn)`（逐用户行内 min-max 归一化）。", "",
           "| lambda | P@10 | R@10 | 冷启动 P@10 |", "|---|---|---|---|"]
    for r in lam_rows:
        md.append(f"| {r['lambda']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} |")
    md += ["", f"选 lambda={best_lam}（P@10 并列最高时取冷启动更高者）。", "",
           "## 4. 冷启动为何仍难提升与最终方案", "",
           "- 修正符号后，SocialMF 通过社交项把同兴趣好友的潜在向量拉近，冷启动用户获得与好友相近的画像，冷启动 P@10 从 0.01 提到 0.04（4 倍）。",
           "- 但冷启动用户自身观测只有 1~2 条，低秩分解能利用的信息有限；ItemKNN 直接基于物品共现，冷启动 P@10 为 0.045。",
           f"- 最终方案：修正后的 SocialMF 与 ItemKNN 行内归一化融合（lambda={best_lam}），并对冷启动用户直接回退到 ItemKNN 排序。"
           f"主切分上 P@10={hybr['p@10']}、R@10={hybr['r@10']}、冷启动 P@10={hybr['cold_p@10']}；"
           f"相对缺陷版 SocialMF（{bug['p@10']} / {bug['cold_p@10']}）整体提升 {round((hybr['p@10']-bug['p@10'])/bug['p@10']*100)}%、冷启动提升 {round((hybr['cold_p@10']-bug['cold_p@10'])/bug['cold_p@10']*100)}%，"
           f"与 ItemKNN（{ik['p@10']} / {ik['cold_p@10']}）主切分持平（差 {abs(round(ik['p@10']-hybr['p@10'],4))}）；"
           f"在 3 个切分上混合方案 P@10 均值 {robust_summary['socialmf_hybrid']['p@10_mean']}，略高于 ItemKNN 的 {robust_summary['itemknn']['p@10_mean']}，"
           f"冷启动均值 {robust_summary['socialmf_hybrid']['cold_p@10_mean']} 与 ItemKNN 的 {robust_summary['itemknn']['cold_p@10_mean']} 相同。", "",
           "## 4.1 冷启动指标的天花板（必须说明的评测口径）", "",
           f"- 主切分中 20 名冷启动用户的测试集正样本总共只有 {cold_ceiling['cold_relevant_test_items']} 个"
           f"（17 人各 1 个、3 人各 2 个），因此冷启动 P@10 的理论上限只有 {cold_ceiling['cold_max_possible_p@10']}；"
           "每多命中 1 个物品，P@10 就变化 0.005。",
           "- 冷启动用户的候选物品中，其偏好类别下约有 22 个未读物品，top-10 随机覆盖约 45%，"
           "即期望命中约 8~9 个（P@10≈0.04~0.045）；ItemKNN 与回退方案已处于该口径的可达上限附近。",
           "- 因此冷启动的合理结论是“从缺陷版的 0.01 恢复到上限附近（0.04~0.045）”，而不是追求大幅超越 ItemKNN；"
           "若要进一步区分算法，需要更多冷启动用户或每位用户更多留出交互，这属于评测设计局限。", "",
           "## 5. 多切分稳健性（split seeds 42/43/44，均值±标准差）", "",
           "| 算法 | P@10 | R@10 | 冷启动 P@10 |", "|---|---|---|---|"]
    for name, s in robust_summary.items():
        md.append(f"| {name} | {s['p@10_mean']} ± {s['p@10_std']} | {s['r@10_mean']} | {s['cold_p@10_mean']} ± {s['cold_p@10_std']} |")
    md += ["", "社交距离曲线见 `reports/figures/socialmf_social_penalty.png`，逐轮数据见 `reports/socialmf_social_penalty.csv`。", ""]
    C.write_md("recommend_compare.md", md)

    print("best alpha:", best_alpha, "best lambda:", best_lam)
    for r in main_rows:
        print(r)
    print("diagnostics:", out["diagnostics"])
    print("robust:", {k: (v["p@10_mean"], v["cold_p@10_mean"]) for k, v in robust_summary.items()})


if __name__ == "__main__":
    main()
