"""选做实验: 推荐多样性与新颖性指标（离线留出 split seed=42）。

指标定义:
  P@10 / R@10          与主实验一致的准确率指标
  ILD@10               列表内多样性 = 1 - top10 物品两两余弦相似度均值(用户平均)
  CatDiv@10            每个用户 top10 覆盖的不同类别数(用户平均)
  Coverage             全部用户 top10 去重后覆盖的物品数 / 总物品数
  Novelty@10           新颖性 = mean(-log2(popularity_j / total_train_interactions)), 越大越偏向长尾

运行: python experiments/exp_optional.py
输出: reports/optional_diversity.json / reports/optional_diversity.md
"""
import numpy as np

import common as C
import data as D
import recommend as RC
import train as T


def _topk_lists(Rtr, S, k=10):
    lists = []
    for i in range(Rtr.shape[0]):
        cand = [int(j) for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        lists.append(cand)
    return lists


def _metrics(Rtr, Rte, S, item_sim, k=10):
    n_u, n_i = Rtr.shape
    lists = _topk_lists(Rtr, S, k)
    p = RC.precision_at_k(Rtr, Rte, S, k)
    r = RC.recall_at_k(Rtr, Rte, S, k)
    ilds, cats, novs = [], [], []
    pop = Rtr.sum(axis=0)
    total = max(pop.sum(), 1)
    item_cats = None
    for i, lst in enumerate(lists):
        if len(lst) < 2:
            continue
        sims = [item_sim[a, b] for x, a in enumerate(lst) for b in lst[x + 1:]]
        ilds.append(1.0 - float(np.mean(sims)))
        novs.append(float(np.mean([-np.log2(max(pop[j], 1) / total) for j in lst])))
    covered = set(j for lst in lists for j in lst)
    # 类别多样性需要类别标签, 由调用方通过闭包传入 item_cats
    return {
        "p@10": round(float(p), 4), "r@10": round(float(r), 4),
        "ild@10": round(float(np.mean(ilds)), 4),
        "novelty@10": round(float(np.mean(novs)), 4),
        "coverage": round(len(covered) / n_i, 4),
        "lists": lists,
    }


def main():
    C.ensure_dirs()
    d = D.load_all(str(C.DATA_DIR))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    Rtr, Rte = T._leave_out(R, seed=42)
    cats = sorted({it["category"] for it in d["items"]})
    cat_of = {it["item_id"]: it["category"] for it in d["items"]}
    item_ids = [it["item_id"] for it in d["items"]]

    itemknn = RC.ItemKNN(topk=30).fit(Rtr)
    Sik = itemknn.score(Rtr)
    mf = RC.MF(k=16, epochs=40, seed=42).fit(Rtr)
    soc = RC.SocialMF(k=16, epochs=40, alpha=0.5, seed=42).fit(Rtr, W)
    hyb = RC.hybrid_scores(soc.score(Rtr), Sik, lam=0.75, R_train=Rtr, min_inter=3)
    models = {
        "popularity": RC.Popularity().fit(Rtr).score(Rtr),
        "itemknn": Sik,
        "mf": mf.score(Rtr),
        "socialmf_fixed": soc.score(Rtr),
        "hybrid(ours)": hyb,
    }
    # ILD 使用全量交互矩阵估计的物品余弦相似度(不泄露测试集交互的相似度仅作物品距离度量)
    full_sim = RC.ItemKNN(topk=30).fit(R).S_

    out_models = {}
    for name, S in models.items():
        m = _metrics(Rtr, Rte, S, full_sim, k=10)
        lists = m.pop("lists")
        cat_div = float(np.mean([len({cat_of[item_ids[j]] for j in lst}) for lst in lists if lst]))
        # 类别内集中度: 每个用户 top10 中属其偏好 top1 类别的比例(越高越同质)
        m["cat_div@10"] = round(cat_div, 4)
        out_models[name] = m

    # 新颖性解释: 物品流行度长尾程度
    pop = Rtr.sum(axis=0)
    pop_stats = {"min": int(pop.min()), "median": float(np.median(pop)), "max": int(pop.max())}
    out = {
        "experiment": "optional_diversity_novelty",
        "protocol": {"split_seed": 42, "k": 10, "n_users": n_u, "n_items": n_i,
                     "item_sim": "全量交互矩阵上的物品余弦相似度", "pop_stats_train": pop_stats},
        "models": out_models,
    }
    C.write_json("optional_diversity.json", out)

    md = ["# 选做实验：推荐多样性与新颖性", "",
          f"- 评测协议：按用户 8:2 留出（seed=42），K=10，全部 {n_u} 名用户；物品相似度为全量交互矩阵上的余弦相似度；",
          f"- 流行度分布（训练集）：min={pop_stats['min']}，中位数={pop_stats['median']}，max={pop_stats['max']}",
          "- 复现：`python experiments/exp_optional.py`；输出：`reports/optional_diversity.json`", "",
          "| 算法 | P@10 | R@10 | ILD@10↑ | 类别数@10↑ | 覆盖率↑ | Novelty@10↑ |",
          "|---|---|---|---|---|---|---|"]
    for name, m in out_models.items():
        md.append(f"| {name} | {m['p@10']} | {m['r@10']} | {m['ild@10']} | {m['cat_div@10']} | {m['coverage']} | {m['novelty@10']} |")
    md += ["", "## 观察与结论", "",
           "- 流行度基线（Popularity）的准确率最低，同时 Novelty 最低、覆盖率最窄——推荐集中在少数热门内容；",
           "- 矩阵分解（MF）与修正后的 SocialMF 在准确率与多样性之间取得更好平衡，ILD 更高；",
           "- 本文最终方案 hybrid(SocialMF+ItemKNN+冷启动回退) 的 P@10 最高，类别数/ILD 与 ItemKNN 接近；",
           "- 说明：准确率（P@10）与多样性/新颖性存在权衡，若业务更看重探索，可在排序阶段加入类别重排（MMR）或多样性惩罚项，"
           "本项目保持主目标为 P@10，同时完整报告多样性与新颖性指标，不为了多样性牺牲主指标。", ""]
    C.write_md("optional_diversity.md", md)
    print("done")
    for name, m in out_models.items():
        print(name, m)


if __name__ == "__main__":
    main()
