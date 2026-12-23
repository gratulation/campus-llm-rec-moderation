"""数据画像与质量核查: 生成数据说明书所需的全部统计数字。

运行: python experiments/exp_data_profile.py
输出: reports/data_profile.json / reports/data_profile.md
"""
import numpy as np

import common as C
import data as D
from collections import Counter


def main():
    C.ensure_dirs()
    d = D.load_all(str(C.DATA_DIR))
    users, items, social, inter, texts, ctx = (d[k] for k in
                                              ("users", "items", "social", "inter", "texts", "context"))
    R = D.build_matrix(inter, len(users), len(items))
    counts = (R > 0).sum(axis=1)
    item_pop = (R > 0).sum(axis=0)

    # 社交图
    gmap = {u["user_id"]: u["group_id"] for u in users}
    same_group = sum(1 for e in social if gmap[e["src"]] == gmap[e["dst"]])
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1

    # 文本
    label_cnt = Counter(t["label"] for t in texts)
    src_cnt = Counter(t["label_source"] for t in texts)
    b_labels = Counter(t["label"] for t in texts if t["label_source"] == "groupB")
    X, y, vocab, labels = D.build_text_matrix(texts)
    lens = [len(t["text"]) for t in texts]
    # 每条文本的上下文特征
    hours = Counter(int(r["hour"]) for r in ctx)
    devices = Counter(r["device"] for r in ctx)
    evening = sum(int(r["is_evening"]) for r in ctx)
    weekend = sum(int(r["is_weekend"]) for r in ctx)

    # 文本是否完全重复
    dup_texts = len(texts) - len(set(t["text"] for t in texts))
    quality = {
        "missing_values": int(sum(1 for rows in d.values() for r in rows for v in r.values() if v == "")),
        "duplicate_user_item_pairs": int(len(inter) - R.sum()),
        "duplicate_texts": int(dup_texts),
        "users_without_interaction": int((counts == 0).sum()),
        "users_with_lt3_interactions": int((counts < 3).sum()),
        "timestamp_min": min(r["ts"] for r in inter),
        "timestamp_max": max(r["ts"] for r in inter),
        "id_ranges_ok": bool(len(users) == 320 and len(items) == 60 and len(texts) == 900),
    }

    out = {
        "counts": {"users": len(users), "items": len(items), "social_edges": len(social),
                   "interactions": len(inter), "texts": len(texts), "context_rows": len(ctx)},
        "interaction": {
            "density": round(float(R.mean()), 4),
            "per_user": {"min": int(counts.min()), "p25": float(np.percentile(counts, 25)),
                         "median": float(np.median(counts)), "p75": float(np.percentile(counts, 75)),
                         "max": int(counts.max()), "mean": round(float(counts.mean()), 2),
                         "std": round(float(counts.std()), 2)},
            "per_item": {"min": int(item_pop.min()), "median": float(np.median(item_pop)),
                         "max": int(item_pop.max()), "mean": round(float(item_pop.mean()), 2)},
            "is_noise_count": int(sum(int(r["is_noise"]) for r in inter)),
            "is_noise_ratio": round(sum(int(r["is_noise"]) for r in inter) / len(inter), 4),
            "action_dist": dict(Counter(r["action"] for r in inter)),
            "items_category": dict(Counter(it["category"] for it in items)),
        },
        "social": {
            "edges": len(social), "avg_degree": round(2 * len(social) / len(users), 2),
            "min_degree": min(deg.values()), "max_degree": max(deg.values()),
            "same_group_edges": same_group, "same_group_ratio": round(same_group / len(social), 4),
            "weight_min": min(float(e["weight"]) for e in social),
            "weight_max": max(float(e["weight"]) for e in social),
        },
        "texts": {
            "label_counts": dict(label_cnt),
            "label_source_counts": dict(src_cnt),
            "second_annotator_ratio": round(src_cnt.get("groupB", 0) / len(texts), 4),
            "groupB_label_counts": dict(b_labels),
            "vocab_size": len(vocab),
            "feature_dim": int(X.shape[1]),
            "length_mean": round(float(np.mean(lens)), 2), "length_min": min(lens), "length_max": max(lens),
            "label_noise_note": "groupB 样本文本取自其他类别模板但保留原标签, 共 %d 条(%.1f%%), "
                                "构成约 %.1f%% 的标注噪声, 对应分类准确率上限约 %.3f。"
                                % (src_cnt.get("groupB", 0), src_cnt.get("groupB", 0) / len(texts) * 100,
                                   src_cnt.get("groupB", 0) / len(texts) * 100,
                                   1 - src_cnt.get("groupB", 0) / len(texts)),
        },
        "context": {
            "evening_rows": evening, "evening_ratio": round(evening / len(ctx), 4),
            "weekend_rows": weekend, "weekend_ratio": round(weekend / len(ctx), 4),
            "devices": dict(devices),
            "hour_top5": dict(sorted(hours.items(), key=lambda kv: -kv[1])[:5]),
            "note": "is_weekend 由 ts 实际星期计算; 基线误把 hour>=18 写入 is_weekend, 已改为 is_evening",
        },
        "quality": quality,
        "split_protocol": {
            "supervised": "分层 60/20/20, seeds 2026-2035",
            "recommend": "按用户留出 20% 交互, _leave_out(seed=42), 冷启动=训练交互<3",
            "random_seed_fixed": "scripts/gen_data.py --seed 20260101",
        },
    }
    C.write_json("data_profile.json", out)

    q = out["quality"]
    md = ["# 数据画像与质量核查", "",
          "复现：`python scripts/gen_data.py --seed 20260101 && python experiments/exp_data_profile.py`", "",
          "## 1. 规模", "", "| 数据集 | 规模 |", "|---|---|",
          f"| 用户 D0 | {len(users)} |", f"| 内容 | {len(items)} |",
          f"| 交互 D1 | {len(inter)}（密度 {out['interaction']['density']}） |",
          f"| 社交边 D3 | {len(social)}（同 group 边占 {out['social']['same_group_ratio']}） |",
          f"| 文本 D2 | {len(texts)}（词表 {len(vocab)} 维 one-hot 字符特征） |",
          f"| 情境 D4 | {len(ctx)} 行（hour/device/is_evening/is_weekend） |", "",
          "## 2. 分布与质量", "",
          f"- 每用户交互数：min={counts.min()}，P25={out['interaction']['per_user']['p25']}，"
          f"中位数={out['interaction']['per_user']['median']}，P75={out['interaction']['per_user']['p75']}，"
          f"max={counts.max()}，均值={out['interaction']['per_user']['mean']}（长尾：{int((counts < 3).sum())} 名用户交互 <3）。",
          f"- 每物品交互数：min={item_pop.min()}，中位数={np.median(item_pop)}，max={item_pop.max()}。",
          f"- 误点噪声 is_noise：{out['interaction']['is_noise_count']} / {len(inter)} = {out['interaction']['is_noise_ratio']*100:.2f}%（任务书 5%）。",
          f"- 社交图：平均度 {out['social']['avg_degree']}，度范围 [{out['social']['min_degree']}, {out['social']['max_degree']}]，"
          f"边权范围 [{out['social']['weight_min']}, {out['social']['weight_max']}]，全部为带权无向边。",
          f"- 文本标签：{out['texts']['label_counts']}；标注来源 {out['texts']['label_source_counts']}，"
          f"第二标注组占 {out['texts']['second_annotator_ratio']*100:.2f}%。",
          f"- 标注一致性/噪声：groupB {src_cnt.get('groupB', 0)} 条文本被换成其他类模板但保留原标签，"
          f"构成约 {out['texts']['second_annotator_ratio']*100:.1f}% 的标签噪声，分类准确率理论上限约 "
          f"{1 - out['texts']['second_annotator_ratio']:.3f}；逻辑回归在测试集上 0.9167 的准确率已接近该上限，"
          "说明继续堆模型收益有限，重点应放在证据可回溯与可解释性。",
          f"- 情境特征：晚间(>=18 点) {evening} 行（{out['context']['evening_ratio']*100:.1f}%），"
          f"周末 {weekend} 行（{out['context']['weekend_ratio']*100:.1f}%），设备分布 {out['context']['devices']}。",
          f"- 数据质量：缺失值 {q['missing_values']}，重复用户-物品对 {q['duplicate_user_item_pairs']}，"
          f"重复文本 {q['duplicate_texts']}（同一模板+话题可能重复），无交互用户 {q['users_without_interaction']} 名，"
          f"时间范围 {q['timestamp_min']} ~ {q['timestamp_max']}。", "",
          "## 3. 字段与预处理约定", "",
          "| 文件 | 字段 | 用途 |", "|---|---|---|",
          "| users.csv | user_id, age, dept, device, group_id, signup_day | 用户画像、ARI 外部校验 |",
          "| items.csv | item_id, title, category, owner_id, created_ts | 内容属性、推荐理由中的类别/来源 |",
          "| interactions.csv | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | D1，构 0/1 隐式反馈矩阵 |",
          "| social.csv | src, dst, weight | D3，构带权无向社交矩阵 W |",
          "| texts.csv | text_id, text, label, label_source | D2，字符词袋 153 维计数特征 |",
          "| context.csv | user_id, item_id, hour, device, is_evening, is_weekend | D4，情境特征（未参与主模型，供扩展） |", "",
          f"- 时间字段说明：`ts` 由 `gen_data.py` 以 `base + timedelta(hours=randint(0, 60*24*14))` 生成，"
          f"实际跨度约 840 天（{q['timestamp_min']} ~ {q['timestamp_max']}），而非字面上的 14 天；"
          "这属于基线生成器的时间单位写法问题，为保持与给定数据一致不做改动，也不影响交互矩阵与留出协议。", "",
          "- 预处理：交互一律按 0/1 隐式反馈；文本按字符计数构造 153 维词袋；聚类特征为用户交互行 L2 归一化；"
          "推荐评测按用户留出 20% 交互并排除训练集已交互物品。", ""]
    C.write_md("data_profile.md", md)
    print("profile written", out["counts"], out["texts"]["second_annotator_ratio"], out["quality"])


if __name__ == "__main__":
    main()
