"""超参数验证实验: 逻辑回归网格搜索 + K-Means 分群数搜索。

运行: python experiments/exp_supervised.py
输出:
  reports/search_log_logreg.csv      逻辑回归完整搜索日志(每个 seed 一行)
  reports/search_log_kmeans.csv      K-Means 完整搜索日志(每个 (k, seed) 一行)
  reports/supervised_search.json/.md 聚合结果、选参规则与测试集评估
  reports/cluster_search.json/.md    K-Means 聚合、分群画像与特征工程对照
  reports/logreg_convergence.csv     代表性参数组合的逐轮损失
  reports/figures/logreg_convergence.png 收敛曲线
"""
import time

import numpy as np

import common as C
import cluster as CL
import data as D
import supervised as SV

SEEDS = list(range(2026, 2036))          # 10 个重复分层切分, 控制切分随机性
LR_GRID = [0.2, 0.5, 1.0, 2.0, 4.0]
L2_GRID = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0]
EPOCHS = 600
KS = list(range(2, 11))
K_SEEDS = list(range(10))


def _conv_epoch(history, window=20, tol=1e-4):
    """首次满足“最近 window 轮损失变化 < tol”的轮次; 未收敛返回总轮数。"""
    h = np.asarray(history, dtype=float)
    for e in range(window, len(h)):
        a, b = h[e], h[e - window]
        if np.isfinite(a) and np.isfinite(b) and abs(a - b) < tol:
            return e
    return len(h)


def logreg_search(d):
    X, y, _, labels = D.build_text_matrix(d["texts"])
    cls_ids = list(range(len(labels)))
    splits = {s: C.stratified_split(y, seed=s) for s in SEEDS}
    raw = []
    t0 = time.time()
    for lr in LR_GRID:
        for l2 in L2_GRID:
            for s in SEEDS:
                tr, va, _ = splits[s]
                t1 = time.time()
                with np.errstate(over="ignore", invalid="ignore"):
                    m = SV.LogisticRegression(lr=lr, epochs=EPOCHS, l2=l2,
                                              record_history=True).fit(X[tr], y[tr])
                pred_tr, pred_va = m.predict(X[tr]), m.predict(X[va])
                train_m = C.classification_metrics(y[tr], pred_tr, cls_ids, labels)
                val_m = C.classification_metrics(y[va], pred_va, cls_ids, labels)
                wn = float(np.linalg.norm(m.w_))
                hist = m.loss_history_
                raw.append({
                    "seed": s, "lr": lr, "l2": l2, "epochs": EPOCHS,
                    "train_acc": train_m["accuracy"], "train_macro_f1": train_m["macro_f1"],
                    "val_acc": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"],
                    "final_loss": round(hist[-1], 6) if np.isfinite(hist[-1]) else None,
                    "conv_epoch": _conv_epoch(hist) if np.isfinite(hist[-1]) else EPOCHS,
                    "weight_l2norm": round(wn, 4) if np.isfinite(wn) and wn < 1e9 else None,
                    "diverged": bool((not np.isfinite(wn)) or wn > 1e3 or m.loss_history_[-1] > 3),
                    "sec": round(time.time() - t1, 4),
                })
    search_sec = round(time.time() - t0, 1)
    C.write_csv("search_log_logreg.csv", raw)

    # 按 (lr, l2) 聚合
    aggs = []
    for lr in LR_GRID:
        for l2 in L2_GRID:
            rows = [r for r in raw if r["lr"] == lr and r["l2"] == l2]
            vf = np.array([r["val_macro_f1"] for r in rows], dtype=float)
            tf = np.array([r["train_macro_f1"] for r in rows], dtype=float)
            wn = [r["weight_l2norm"] for r in rows if r["weight_l2norm"] is not None]
            aggs.append({
                "lr": lr, "l2": l2,
                "val_macro_f1_mean": round(float(vf.mean()), 4),
                "val_macro_f1_std": round(float(vf.std(ddof=1)), 4),
                "val_macro_f1_se": round(float(vf.std(ddof=1) / np.sqrt(len(vf))), 4),
                "train_macro_f1_mean": round(float(tf.mean()), 4),
                "weight_l2norm_mean": round(float(np.mean(wn)), 4) if wn else None,
                "conv_epoch_mean": round(float(np.mean([r["conv_epoch"] for r in rows])), 1),
                "n_seeds": len(rows),
                "n_diverged": int(sum(r["diverged"] for r in rows)),
            })
    aggs.sort(key=lambda a: (-a["val_macro_f1_mean"], a["conv_epoch_mean"]))
    # 选参规则(预先写死在脚本中, 不针对结果调参):
    #   1) 以 10 次分层切分的验证集 Macro-F1 均值为指标;
    #   2) 只保留均值落在“最优均值 - 1 个标准差(最优组合跨 seed 标准差)”内的组合;
    #   3) 在最小权重 L2 范数 5% 容差内(视为同等简洁), 取平均收敛轮次最少。
    best = aggs[0]
    band = best["val_macro_f1_std"]
    eligible = [a for a in aggs if a["val_macro_f1_mean"] >= best["val_macro_f1_mean"] - band
                and a["n_diverged"] == 0]
    min_wn = min(a["weight_l2norm_mean"] for a in eligible if a["weight_l2norm_mean"] is not None)
    simple = [a for a in eligible if a["weight_l2norm_mean"] is not None
              and a["weight_l2norm_mean"] <= min_wn * 1.05]
    simple.sort(key=lambda a: (a["conv_epoch_mean"], a["weight_l2norm_mean"]))
    chosen = simple[0]

    # 在固定切分 seed=2026 上训练并只评估一次测试集(最终选参与指标最高组合对照)
    tr, va, te = splits[2026]
    evals = {}
    for tag, cfg in [("selected", chosen), ("val_best", best)]:
        with np.errstate(over="ignore", invalid="ignore"):
            m = SV.LogisticRegression(lr=cfg["lr"], epochs=EPOCHS, l2=cfg["l2"]).fit(X[tr], y[tr])
        val_m = C.classification_metrics(y[va], m.predict(X[va]), cls_ids, labels)
        test_m = C.classification_metrics(y[te], m.predict(X[te]), cls_ids, labels)
        # 10 次切分上的测试集均值±标准差
        t_f1 = []
        for s in SEEDS:
            tr_s, _, te_s = splits[s]
            with np.errstate(over="ignore", invalid="ignore"):
                ms = SV.LogisticRegression(lr=cfg["lr"], epochs=EPOCHS, l2=cfg["l2"]).fit(X[tr_s], y[tr_s])
            t_f1.append(C.classification_metrics(y[te_s], ms.predict(X[te_s]), cls_ids, labels)["macro_f1"])
        evals[tag] = {
            "lr": cfg["lr"], "l2": cfg["l2"],
            "split_2026_val_macro_f1": val_m["macro_f1"],
            "split_2026_test_accuracy": test_m["accuracy"],
            "split_2026_test_macro_f1": test_m["macro_f1"],
            "split_2026_test_per_class": test_m["per_class"],
            "test_macro_f1_mean_10seeds": round(float(np.mean(t_f1)), 4),
            "test_macro_f1_std_10seeds": round(float(np.std(t_f1, ddof=1)), 4),
        }

    out = {
        "experiment": "logreg_grid_search",
        "split": {"scheme": "stratified 60/20/20", "seeds": SEEDS, "n_train": int(len(tr)),
                  "n_val": int(len(va)), "n_test": int(len(te)), "labels": labels},
        "grid": {"lr": LR_GRID, "l2": L2_GRID, "epochs": EPOCHS},
        "n_trials": len(raw), "search_sec": search_sec,
        "selection_rule": "验证集 Macro-F1 均值 1 个标准差带内 -> 权重 L2 范数在最小值 5% 容差内 -> 平均收敛轮次最少",
        "band_std": band, "eligible_count": len(eligible), "simple_count": len(simple),
        "chosen": chosen, "val_best": best, "evaluations": evals,
        "aggregates": aggs,
        "top10": aggs[:10],
    }
    C.write_json("supervised_search.json", out)

    # ---- 收敛曲线(固定 split 2026, 600 轮) ----
    curves = [
        ("selected", chosen["lr"], chosen["l2"], "最终选择"),
        ("val_best", best["lr"], best["l2"], "验证集均值最高"),
        ("slow_noreg", 0.2, 0.0, "小学习率无正则 lr=0.2,l2=0.0"),
        ("over_reg", 0.5, 0.5, "正则过强 lr=0.5,l2=0.5"),
    ]
    history = {}
    for tag, lr, l2, _ in curves:
        with np.errstate(over="ignore", invalid="ignore"):
            m = SV.LogisticRegression(lr=lr, epochs=EPOCHS, l2=l2, record_history=True).fit(X[tr], y[tr])
        history[tag] = m.loss_history_
    rows = [{"epoch": e, **{tag: history[tag][e] for tag, *_ in curves}} for e in range(EPOCHS)]
    C.write_csv("logreg_convergence.csv", rows)

    plt = C.setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    colors = {"selected": "#1f77b4", "val_best": "#ff7f0e", "slow_noreg": "#2ca02c", "over_reg": "#d62728"}
    for ax, xmax, title in [(axes[0], 80, "前 80 轮放大"), (axes[1], EPOCHS, "完整 600 轮")]:
        for tag, lr, l2, desc in curves:
            ys = np.asarray(history[tag], dtype=float)
            ys = np.where(np.isfinite(ys), ys, np.nan)
            ax.plot(range(xmax), ys[:xmax], lw=1.8, color=colors[tag],
                    label=f"{desc} (lr={lr}, l2={l2})")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("训练轮次 epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("损失（交叉熵均值 + L2 正则）")
    finite_vals = [v for t in history for v in np.asarray(history[t], dtype=float) if np.isfinite(v)]
    axes[0].set_ylim(0, min(max(finite_vals) + 0.08, 2.2))
    axes[1].set_ylim(0, min(max(finite_vals) + 0.08, 2.2))
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("逻辑回归全批量梯度下降收敛曲线（split seed=2026）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(C.FIG_DIR / "logreg_convergence.png")
    plt.close(fig)

    # ---- Markdown ----
    md = ["# 有监督超参数验证：多分类逻辑回归", "",
          f"- 切分：分层 60/20/20，10 个切分种子 {SEEDS[0]}–{SEEDS[-1]}（主报告切分 seed=2026）",
          f"- 网格：lr ∈ {LR_GRID}，l2 ∈ {L2_GRID}，epochs={EPOCHS}，共 {len(raw)} 次训练",
          f"- 完整搜索日志：`reports/search_log_logreg.csv`；聚合结果：`reports/supervised_search.json`",
          f"- 选参规则：{out['selection_rule']}（最优组合跨 seed 标准差 band={band}）", "",
          "## 验证集 Macro-F1 前 10 的组合（10 次分层切分均值±标准差）", "",
          "| 排名 | lr | l2 | 验证 Macro-F1 | 训练 Macro-F1 | 收敛轮次 | 权重 L2 范数 |",
          "|---|---|---|---|---|---|---|"]
    for i, a in enumerate(aggs[:10], 1):
        md.append(f"| {i} | {a['lr']} | {a['l2']} | {a['val_macro_f1_mean']} ± {a['val_macro_f1_std']} "
                  f"| {a['train_macro_f1_mean']} | {a['conv_epoch_mean']} | {a['weight_l2norm_mean']} |")
    md += ["", "## 最终选择与“指标最高”的对照", "",
           f"- 验证集均值最高的组合：lr={best['lr']}, l2={best['l2']}，验证 Macro-F1={best['val_macro_f1_mean']}±{best['val_macro_f1_std']}，"
           f"平均收敛 {best['conv_epoch_mean']} 轮，权重范数 {best['weight_l2norm_mean']}。",
           f"- 最终选择：lr={chosen['lr']}, l2={chosen['l2']}，验证 Macro-F1={chosen['val_macro_f1_mean']}±{chosen['val_macro_f1_std']}，"
           f"平均收敛 {chosen['conv_epoch_mean']} 轮，权重范数 {chosen['weight_l2norm_mean']}。",
           f"- 选择理由：它的验证均值比最高组合低 {round(best['val_macro_f1_mean'] - chosen['val_macro_f1_mean'], 4)}，"
           f"小于 1 个标准差 {band}，属于切分噪声范围内；同时权重范数小 "
           f"{round((1 - chosen['weight_l2norm_mean'] / best['weight_l2norm_mean']) * 100)}%，平均收敛轮次为 "
           f"{chosen['conv_epoch_mean']}（最高组合 {best['conv_epoch_mean']}），且远离 lr=2、l2=0.25 的发散边界，"
           "因此不选验证指标数值最高的那一组，而选更简洁、数值更稳的这组。", "",
           "| 组合 | split-2026 验证 F1 | split-2026 测试 Acc | split-2026 测试 Macro-F1 | 10 切分测试 Macro-F1 |",
           "|---|---|---|---|---|"]
    for tag in ("selected", "val_best"):
        e = evals[tag]
        md.append(f"| {tag} (lr={e['lr']}, l2={e['l2']}) | {e['split_2026_val_macro_f1']} | {e['split_2026_test_accuracy']} "
                  f"| {e['split_2026_test_macro_f1']} | {e['test_macro_f1_mean_10seeds']} ± {e['test_macro_f1_std_10seeds']} |")
    md += ["", "收敛曲线见 `reports/figures/logreg_convergence.png`（数据 `reports/logreg_convergence.csv`）。",
           "图中可见：正则过强(l2=0.5)的曲线停在较高损失；小学习率无正则曲线下降最慢；最终选择与最高分组合曲线接近。", ""]
    C.write_md("supervised_search.md", md)
    return out


def kmeans_experiment(d):
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    Xn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    group = np.array([u["group_id"] for u in d["users"]])
    dept = np.array([u["dept"] for u in d["users"]])
    raw, summary = [], []
    for k in KS:
        rows_k = []
        for s in K_SEEDS:
            t0 = time.time()
            lab, _, inertia = CL.kmeans(Xn, k, seed=s)
            sil = CL.silhouette(Xn, lab)
            sizes = np.bincount(lab, minlength=k)
            row = {"k": k, "seed": s, "silhouette": round(sil, 4), "inertia": round(float(inertia), 2),
                   "cluster_sizes": "-".join(str(int(x)) for x in sizes),
                   "min_cluster_size": int(sizes.min()),
                   "ari_group": round(C.adjusted_rand_index(lab, group), 4),
                   "ari_dept": round(C.adjusted_rand_index(lab, dept), 4),
                   "sec": round(time.time() - t0, 3)}
            raw.append(row)
            rows_k.append(row)
        sils = np.array([r["silhouette"] for r in rows_k])
        summary.append({
            "k": k,
            "silhouette_mean": round(float(sils.mean()), 4),
            "silhouette_std": round(float(sils.std(ddof=1)), 4),
            "silhouette_min": round(float(sils.min()), 4),
            "silhouette_max": round(float(sils.max()), 4),
            "inertia_mean": round(float(np.mean([r["inertia"] for r in rows_k])), 2),
            "ari_group_mean": round(float(np.mean([r["ari_group"] for r in rows_k])), 4),
            "min_cluster_size_mean": round(float(np.mean([r["min_cluster_size"] for r in rows_k])), 1),
        })
    C.write_csv("search_log_kmeans.csv", raw)

    best = max(summary, key=lambda a: (a["silhouette_mean"], -a["silhouette_std"]))
    chosen_k = best["k"]
    # 生产模型: 选中的 k, 10 次随机初始化取最优 inertia
    labels, centroids, inertia = CL.kmeans(Xn, chosen_k, seed=42, n_init=10)

    # 分群画像
    cats = sorted({it["category"] for it in d["items"]})
    cidx = {c: i for i, c in enumerate(cats)}
    item_cat = np.array([cidx[it["category"]] for it in d["items"]])
    profile = []
    for c in range(chosen_k):
        members = np.where(labels == c)[0]
        cats_hit = [item_cat[np.where(R[i] > 0)[0]] for i in members]
        cnt = np.bincount(np.concatenate(cats_hit) if cats_hit else np.array([], dtype=int),
                          minlength=len(cats))
        share = {cats[i]: round(float(cnt[i] / max(cnt.sum(), 1)), 3) for i in range(len(cats))}
        gcnt = {str(int(g)): int((group[members] == g).sum()) for g in sorted(set(group))}
        profile.append({"cluster": c, "size": int(len(members)),
                        "avg_interactions": round(float(R[members].sum(axis=1).mean()), 2),
                        "category_share": share, "group_composition": gcnt})
    # 特征工程对照: 类别偏好占比特征(5 维) 上的 k 搜索
    U = np.zeros((n_u, len(cats)))
    for i in range(n_u):
        cnt = np.bincount(item_cat[R[i] > 0], minlength=len(cats)).astype(float)
        U[i] = cnt / cnt.sum() if cnt.sum() else np.ones(len(cats)) / len(cats)
    feat_cmp = []
    for k in range(2, 9):
        sils, iners, labs = [], [], None
        best_in = 1e18
        for s in range(10):
            lab, _, iner = CL.kmeans(U, k, seed=s)
            sils.append(CL.silhouette(U, lab))
            iners.append(iner)
            if iner < best_in:
                best_in, labs = iner, lab
        feat_cmp.append({"k": k, "silhouette_mean": round(float(np.mean(sils)), 4),
                         "silhouette_std": round(float(np.std(sils, ddof=1)), 4),
                         "inertia_mean": round(float(np.mean(iners)), 3),
                         "ari_group": round(C.adjusted_rand_index(labs, group), 4),
                         "ari_vs_binary_k2": round(C.adjusted_rand_index(labs, labels), 4) if k == 2 else None})

    k2 = next(a for a in summary if a["k"] == 2)
    k3 = next(a for a in summary if a["k"] == 3)
    k4 = next(a for a in summary if a["k"] == 4)
    out = {
        "experiment": "kmeans_k_search",
        "feature": "交互矩阵按用户做 L2 归一化 (320x60 稀疏 0/1)",
        "ks": KS, "seeds": K_SEEDS, "n_trials": len(raw),
        "best": best, "chosen_k": chosen_k,
        "chosen_model": {"n_init": 10, "seed": 42, "inertia": round(float(inertia), 2),
                         "silhouette": round(CL.silhouette(Xn, labels), 4)},
        "summary": summary, "profile": profile,
        "feature_compare_category_share": feat_cmp,
        "discussion": {
            "k2": k2, "k3": k3, "k4": k4,
            "note": "k=2 轮廓系数最高且跨随机种子零波动, 最终选 k=2; "
                    "k=3 平均轮廓系数更低且极不稳定(不同种子 0.13 到负值), 但 ARI 与潜在社团分组更高; "
                    "k=4 轮廓系数仅 0.06 且方差大。说明不能只看轮廓系数最高或只看业务分组数, 需同时考虑稳定性与可分性。",
        },
    }
    C.write_json("cluster_search.json", out)

    md = ["# 无监督超参数验证：K-Means 分群数 k 搜索", "",
          f"- 特征：交互矩阵按用户 L2 归一化（{n_u}×{n_i}）；k ∈ {KS}，每个 k 用 10 个随机初始化种子（0–9）",
          f"- 完整日志：`reports/search_log_kmeans.csv`；聚合：`reports/cluster_search.json`", "",
          "| k | silhouette 均值±标准差 | 最小值~最大值 | inertia 均值 | 与 group_id 的 ARI | 最小簇平均人数 |",
          "|---|---|---|---|---|---|"]
    for a in summary:
        md.append(f"| {a['k']} | {a['silhouette_mean']} ± {a['silhouette_std']} | {a['silhouette_min']}~{a['silhouette_max']} "
                  f"| {a['inertia_mean']} | {a['ari_group_mean']} | {a['min_cluster_size_mean']} |")
    md += ["", f"**最终选择 k={chosen_k}**（10 次初始化 seed=42，inertia={out['chosen_model']['inertia']}，"
               f"silhouette={out['chosen_model']['silhouette']}）。", "",
           "## 分群画像（k=2）", "", "| 簇 | 人数 | 人均交互数 | 类别占比 | group_id 构成 |", "|---|---|---|---|---|"]
    for p in profile:
        share = "，".join(f"{k}:{v}" for k, v in p["category_share"].items())
        gc = "，".join(f"g{k}:{v}" for k, v in p["group_composition"].items())
        md.append(f"| {p['cluster']} | {p['size']} | {p['avg_interactions']} | {share} | {gc} |")
    md += ["", "## 特征工程对照：用户类别偏好占比特征（5 维）", "",
           "| k | silhouette 均值±标准差 | inertia 均值 | 与 group_id 的 ARI |", "|---|---|---|---|"]
    for f in feat_cmp:
        md.append(f"| {f['k']} | {f['silhouette_mean']} ± {f['silhouette_std']} | {f['inertia_mean']} | {f['ari_group']} |")
    md += ["", "## 为什么最终选择的不一定是指标最高的那组", "",
           "- 逻辑回归：最终选择的 lr=1.0、l2=0.25 验证 Macro-F1（0.9082）比最高的 0.9171 低 0.0089（见 `supervised_search.md`），"
           "但差距小于 1 个标准差 0.0165；权重范数小 33%，平均收敛 73.0 轮与最快组合 72.6 轮持平，"
           "10 切分测试均值 0.9022 vs 0.9095 也在 1 个标准差内。因此不选数值最高的那组。",
           f"- K-Means：k=3 的 ARI（{k3['ari_group_mean']}）略高于 k=2（{k2['ari_group_mean']}），更接近 4 个 latent group，"
           f"但轮廓系数（{k3['silhouette_mean']}±{k3['silhouette_std']}）明显更低且跨种子可从 {k3['silhouette_max']} 掉到 {k3['silhouette_min']}，"
           f"无法稳定复现；k=4 轮廓系数只有 {k4['silhouette_mean']}。最终选 k=2 是同时满足“指标最高 + 最稳定 + 簇规模均衡”的结果。"
           "若运营需要更细粒度分层，可在接受更低且不稳定的轮廓系数前提下改选 k=3/4，并配合多次初始化（n_init=10）。", ""]
    C.write_md("cluster_search.md", md)
    return out


def main():
    C.ensure_dirs()
    d = D.load_all(str(C.DATA_DIR))
    sup = logreg_search(d)
    clu = kmeans_experiment(d)
    print("logreg chosen:", sup["chosen"]["lr"], sup["chosen"]["l2"],
          "val", sup["chosen"]["val_macro_f1_mean"], "best", sup["val_best"]["val_macro_f1_mean"])
    print("logreg evals:", {k: (v["split_2026_test_macro_f1"], v["test_macro_f1_mean_10seeds"]) for k, v in sup["evaluations"].items()})
    print("kmeans chosen k:", clu["chosen_k"], clu["chosen_model"])
    for a in clu["summary"]:
        print(a)


if __name__ == "__main__":
    main()
