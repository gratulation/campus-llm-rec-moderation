"""可解释性核验: 逐用户检查推荐理由的依据是否真实可复核。

检查项(对全部 320 名用户, k=10):
  1) 推荐物品均未被该用户交互过;
  2) item_similarity 依据的来源物品真实存在于该用户交互历史中;
  3) 记录的相似度与物品余弦相似度矩阵一致(四位小数容差);
  4) 类别匹配标记与物品类别一致; basis_text 含来源物品标题;
  5) 每条推荐都有非空 reason。

运行: python experiments/exp_explain.py
输出: reports/explain_check.json / reports/explain_check.md
"""
import os
import sys
import time

import common as C

if str(C.ROOT / "app") not in sys.path:
    sys.path.insert(0, str(C.ROOT / "app"))

import service as SV  # noqa: E402


def main():
    C.ensure_dirs()
    svc = SV.RecommendService.build(C.ROOT / "data", backend="mock", audit_path=None)
    total_recs, total_personal, sim_basis, pop_basis = 0, 0, 0, 0
    violations = []
    examples = []
    t0 = time.time()
    verified_users = 0
    for ui, uid in enumerate(svc.user_ids):
        out = svc.recommend(uid, k=10)
        total_recs += len(out)
        user_ok = True
        for rec in out:
            if rec["source"] != "personal":
                continue
            total_personal += 1
            j = svc.item_ids.index(rec["item_id"])
            if svc.R[ui, j] > 0:
                violations.append({"user": uid, "item": rec["item_id"], "type": "interacted_item_recommended"})
                user_ok = False
            basis = rec["basis"]
            if basis["type"] == "item_similarity":
                sim_basis += 1
                src = svc.item_ids.index(basis["source_item_id"])
                if svc.R[ui, src] <= 0:
                    violations.append({"user": uid, "item": rec["item_id"], "type": "basis_not_in_history"})
                    user_ok = False
                sim_true = float(svc.item_sim[src, j])
                if abs(sim_true - basis["similarity"]) > 1e-3:
                    violations.append({"user": uid, "item": rec["item_id"], "type": "similarity_mismatch",
                                       "recorded": basis["similarity"], "true": round(sim_true, 4)})
                    user_ok = False
                if basis["category_match"] != (svc.items[src]["category"] == svc.items[j]["category"]):
                    violations.append({"user": uid, "item": rec["item_id"], "type": "category_flag_mismatch"})
                    user_ok = False
                if basis["source_title"] not in rec["basis_text"]:
                    violations.append({"user": uid, "item": rec["item_id"], "type": "basis_text_missing_title"})
                    user_ok = False
            elif basis["type"] == "popularity":
                pop_basis += 1
            else:
                violations.append({"user": uid, "item": rec["item_id"], "type": f"unknown_basis:{basis['type']}"})
                user_ok = False
            if not rec.get("reason"):
                violations.append({"user": uid, "item": rec["item_id"], "type": "empty_reason"})
                user_ok = False
        if user_ok:
            verified_users += 1
        if uid in ("u0020", "u0320", "u0100") or len(examples) < 2:
            if out and all(e["user"] != uid for e in examples):
                examples.append({"user": uid,
                                 "items": [{"item_id": x["item_id"], "title": x["title"],
                                            "reason": x["reason"], "basis_text": x["basis_text"],
                                            "basis": x["basis"]} for x in out[:3]]})
    sec = round(time.time() - t0, 2)
    out = {
        "experiment": "explainability_verification",
        "users": len(svc.user_ids), "verified_users": verified_users,
        "total_recommendations": total_recs, "personal_recommendations": total_personal,
        "item_similarity_basis": sim_basis, "popularity_basis": pop_basis,
        "violations": violations, "violation_count": len(violations),
        "verification_rate": round(verified_users / len(svc.user_ids), 4),
        "sec": sec, "examples": examples,
        "checks": ["推荐物品未交互", "依据来源物品在交互历史中", "相似度与物品余弦矩阵一致(容差1e-3)",
                   "类别匹配标记一致", "basis_text 含来源标题", "reason 非空"],
    }
    C.write_json("explain_check.json", out)

    md = ["# 可解释性核验报告", "",
          f"- 对象：全部 {len(svc.user_ids)} 名用户，每人 k=10（优化后的推荐服务）",
          f"- 推荐总数 {total_recs}，其中个性化推荐 {total_personal}（相似度依据 {sim_basis}，冷门回退依据 {pop_basis}）",
          f"- 逐项核验全部通过的用户：{verified_users}/{len(svc.user_ids)}（{out['verification_rate']*100:.1f}%），违规项 {len(violations)} 条",
          f"- 复现：`python experiments/exp_explain.py`；明细：`reports/explain_check.json`（耗时 {sec}s）", "",
          "## 核验规则", "",
          "1. 推荐物品不能出现在该用户的交互历史中；",
          "2. `basis.source_item_id` 必须是该用户交互过的物品；",
          "3. `basis.similarity` 必须等于物品余弦相似度矩阵 `ItemKNN.S_[source, item]`（四位小数，容差 1e-3）；",
          "4. `basis.category_match` 与两物品类别是否相同一致，`basis_text` 中必须出现来源物品标题；",
          "5. 每条推荐必须有非空 `reason`（批量解释生成或本地模板）。", "",
          "## 示例", ""]
    for e in examples:
        md.append(f"### 用户 {e['user']}")
        md.append("")
        md.append("| 推荐物品 | 理由 | 可核验依据文本 | basis |")
        md.append("|---|---|---|---|")
        for x in e["items"]:
            md.append(f"| {x['title']} ({x['item_id']}) | {x['reason']} | {x['basis_text']} | `{x['basis']}` |")
        md.append("")
    if violations:
        md += ["## 违规项", "", "```json", str(violations[:20]), "```", ""]
    C.write_md("explain_check.md", md)
    print("verified users:", verified_users, "/", len(svc.user_ids), "recs:", total_recs,
          "personal:", total_personal, "sim:", sim_basis, "pop:", pop_basis, "violations:", len(violations), "sec:", sec)


if __name__ == "__main__":
    main()
