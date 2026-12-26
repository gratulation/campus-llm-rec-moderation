"""推荐与审核服务层。

集中放置业务逻辑, 供 FastAPI 路由(app/main.py)与性能基准脚本复用:
  - 启动时训练 SocialMF + ItemKNN 并一次性计算全量评分矩阵, 批量为每个用户预排 Top-50 未读候选;
  - 推荐接口按 (user, k, version) 缓存完整响应, 新内容通过审核发布后版本号递增使缓存失效;
  - 每条推荐附可核验依据 basis(来源物品、相似度、类别)与自然语言理由 reason;
  - 解释生成走一次批量调用(explain_batch), 不再逐条调用模型;
  - 审核记录落盘 JSONL, 通过审核的文本进入推荐池顶部(闭环);
  - 保留 recommend_naive() 作为优化前对照: 每次请求重算评分、逐个过滤排序、逐条调用解释模型、无缓存。
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

MAX_K = 50
PUBLISHED_IN_FEED = 2
SOCIAL_ALPHA = 0.5
HYBRID_LAMBDA = 0.75
COLD_MIN_INTER = 3


def _ms(t0, t1):
    return round((t1 - t0) * 1000.0, 4)


class RecommendService:
    def __init__(self, users, items, R, item_sim, base_scores, llm,
                 recompute_fn=None, audit_path=None, warm_sec=0.0,
                 social_meta=None):
        self.users = list(users)
        self.items = list(items)
        self.user_ids = [u["user_id"] for u in self.users]
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.item_ids = [it["item_id"] for it in self.items]
        self.item_meta = {it["item_id"]: it for it in self.items}
        self.R = np.asarray(R, dtype=np.float32)
        self.R_bool = self.R > 0
        self.item_sim = np.asarray(item_sim, dtype=np.float32)
        self.base_scores = np.asarray(base_scores, dtype=np.float32)
        self.llm = llm
        self.recompute_fn = recompute_fn or (lambda: self.base_scores.copy())
        self.audit_path = Path(audit_path) if audit_path else None
        self.warm_sec = round(float(warm_sec), 3)
        self.social_meta = social_meta or {}
        self.cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.version = 0
        self.audit = []
        self.published = []
        if self.audit_path is not None:
            self._load_audit()
        self._precompute_candidates()

    # ---------- 构建 ----------
    @classmethod
    def build(cls, data_dir=None, backend=None, llm=None, audit_path=None,
              use_social=True, epochs=40):
        t0 = time.perf_counter()
        data_dir = Path(data_dir) if data_dir else ROOT / "data"
        d = D.load_all(str(data_dir))
        users, items = d["users"], d["items"]
        n_u, n_i = len(users), len(items)
        R = D.build_matrix(d["inter"], n_u, n_i)
        llm = llm or llm_client.LLMClient(backend=backend)
        itemknn = RC.ItemKNN(topk=30).fit(R)
        S_item = itemknn.score(R)
        if use_social:
            W = np.zeros((n_u, n_u), dtype=np.float32)
            for a, b, w in D.social_edges(d["social"], n_u):
                W[a, b] = W[b, a] = w
            social = RC.SocialMF(k=16, epochs=epochs, alpha=SOCIAL_ALPHA, seed=42).fit(R, W)
            base_scores = RC.hybrid_scores(social.score(R), S_item, lam=HYBRID_LAMBDA,
                                           R_train=R, min_inter=COLD_MIN_INTER)

            def recompute():
                return RC.hybrid_scores(social.score(R), itemknn.score(R), lam=HYBRID_LAMBDA,
                                        R_train=R, min_inter=COLD_MIN_INTER)

            meta = {"engine": "SocialMF(alpha=0.5)+ItemKNN(lam=0.75)+冷启动回退", "epochs": epochs,
                    "social_consistency": social.social_consistency(W)}
        else:
            base_scores = S_item

            def recompute():
                return itemknn.score(R)

            meta = {"engine": "ItemKNN(topk=30)"}
        warm = time.perf_counter() - t0
        return cls(users, items, R, itemknn.S_, base_scores, llm, recompute_fn=recompute,
                   audit_path=audit_path, warm_sec=warm, social_meta=meta)

    def _precompute_candidates(self, max_k=MAX_K):
        """批处理: 一次性为所有用户排出未交互物品的候选顺序(排除已交互物品)。"""
        order = np.argsort(-self.base_scores, axis=1, kind="stable")
        self.cand_ranked = []
        for i in range(self.R.shape[0]):
            row_order = order[i]
            allowed = row_order[~self.R_bool[i, row_order]]
            self.cand_ranked.append(allowed[:max_k].astype(np.int32))

    # ---------- 审核记录 ----------
    def _load_audit(self):
        if self.audit_path is not None and self.audit_path.exists():
            for line in self.audit_path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                self.audit.append(rec)
                if rec.get("published"):
                    self.published.append(rec)

    def _append_audit(self, rec):
        self.audit.append(rec)
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def publish(self, text):
        """审核并发布: 通过后进入推荐池并递增版本使缓存失效。"""
        text = (text or "").strip()
        res = self.llm.moderate(text)
        passed = res.get("label") == "normal"
        rec = {"audit_id": f"a{len(self.audit) + 1:05d}",
               "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "text": text, **res, "published": bool(passed)}
        if passed:
            self.published.append(rec)
            self.version += 1
            self.cache.clear()
        self._append_audit(rec)
        return rec

    def recent_audit(self, limit=20):
        limit = max(1, min(int(limit), 100))
        return list(reversed(self.audit[-limit:]))

    # ---------- 推荐 ----------
    def _personal_basis(self, ui, j):
        """为(用户, 物品)构造可核验依据: 来源物品必须真实出现在该用户交互历史里。"""
        it = self.items[j]
        hist = np.where(self.R_bool[ui])[0]
        if len(hist):
            sims = self.item_sim[hist, j]
            pos = int(np.argmax(sims))
            src = int(hist[pos])
            sim = float(sims[pos])
            src_it = self.items[src]
            if sim > 0:
                match = src_it["category"] == it["category"]
                basis = {"type": "item_similarity", "source_item_id": src_it["item_id"],
                         "source_title": src_it["title"], "source_category": src_it["category"],
                         "similarity": round(sim, 4), "category_match": bool(match)}
                basis_text = (f"你曾浏览《{src_it['title']}》（{src_it['category']}），"
                              f"与本条物品余弦相似度 {sim:.2f}"
                              + ("，同类别" if match else ""))
                short = f"《{src_it['title']}》所在的{src_it['category']}内容"
                return basis, basis_text, short
        basis = {"type": "popularity", "note": "该用户暂无可用历史行为，按全站热度推荐"}
        basis_text = f"暂无历史行为，按全站热度排序（{it['category']}）"
        short = f"全站热门的{it['category']}内容"
        return basis, basis_text, short

    def _compose(self, ui, cand, timings, n_pub=0):
        """由候选列表组装响应: 可核验依据 + 批量解释 + 已发布内容置顶。"""
        t0 = time.perf_counter()
        personal = []
        for j in cand:
            it = self.items[int(j)]
            basis, basis_text, short = self._personal_basis(ui, int(j))
            personal.append({"item_id": it["item_id"], "title": it["title"],
                             "category": it["category"],
                             "score": round(float(self.base_scores[ui, int(j)]), 4),
                             "source": "personal", "basis": basis,
                             "basis_text": basis_text, "short_reason": short})
        t1 = time.perf_counter()
        timings["basis_reason"] = _ms(t0, t1)

        t0 = time.perf_counter()
        if personal:
            expl = self.llm.explain_batch(self.user_ids[ui], [
                {"item_id": p["item_id"], "title": p["title"], "reason": p["short_reason"]}
                for p in personal])
            llm_calls = 1
        else:
            expl, llm_calls = {}, 0
        t1 = time.perf_counter()
        timings["explain_batch"] = _ms(t0, t1)

        t0 = time.perf_counter()
        out = []
        for rec in (self.published[-n_pub:][::-1] if n_pub else []):
            out.append({"item_id": rec["audit_id"], "title": rec["text"][:24],
                        "category": "社区发布", "score": None, "source": "published",
                        "basis": {"type": "published", "audit_id": rec["audit_id"],
                                  "evidence": rec.get("evidence", "")},
                        "basis_text": f"发布记录 {rec['audit_id']}（审核通过，证据「{rec.get('evidence', '')}」）",
                        "reason": "社区新发布内容，已通过审核后进入推荐池"})
        for p in personal:
            reason = expl.get(p["item_id"],
                              f"因为你关注{p['short_reason']}，所以为你推荐《{p['title']}》。")
            out.append({"item_id": p["item_id"], "title": p["title"], "category": p["category"],
                        "score": p["score"], "source": "personal", "basis": p["basis"],
                        "basis_text": p["basis_text"], "reason": reason})
        t1 = time.perf_counter()
        timings["assemble"] = _ms(t0, t1)
        return out, llm_calls

    def recommend(self, user_id, k=10, with_meta=False):
        """优化后的推荐入口: 预计算候选 + 响应缓存 + 批量解释。"""
        if user_id not in self.user_index:
            raise KeyError(user_id)
        ui = self.user_index[user_id]
        k = max(1, min(int(k), MAX_K))
        t_start = time.perf_counter()
        timings = {}
        key = (ui, k, self.version)
        t0 = time.perf_counter()
        cached = self.cache.get(key)
        t1 = time.perf_counter()
        timings["cache_lookup"] = _ms(t0, t1)
        if cached is not None:
            self.cache_hits += 1
            total = _ms(t_start, time.perf_counter())
            meta = {"cache_hit": True, "llm_calls": 0, "phases_ms": timings,
                    "total_ms": total, "version": self.version}
            return (cached, meta) if with_meta else cached

        self.cache_misses += 1
        # 已通过审核发布的内容置顶展示, 但最多占 min(2, k-1) 个位置, 保证总条数仍为 k
        n_pub = min(len(self.published), PUBLISHED_IN_FEED, max(0, k - 1))
        t0 = time.perf_counter()
        cand = self.cand_ranked[ui][:max(0, k - n_pub)]
        t1 = time.perf_counter()
        timings["rank_select"] = _ms(t0, t1)
        out, llm_calls = self._compose(ui, cand, timings, n_pub=n_pub)
        self.cache[key] = out
        total = _ms(t_start, time.perf_counter())
        meta = {"cache_hit": False, "llm_calls": llm_calls, "phases_ms": timings,
                "total_ms": total, "version": self.version}
        return (out, meta) if with_meta else out

    def recommend_naive(self, user_id, k=10, with_meta=False):
        """优化前对照实现: 每次请求重算全量评分、逐物品过滤排序、逐条调用解释模型、无缓存。"""
        if user_id not in self.user_index:
            raise KeyError(user_id)
        ui = self.user_index[user_id]
        k = max(1, min(int(k), MAX_K))
        t_start = time.perf_counter()
        timings = {}
        t0 = time.perf_counter()
        S = self.recompute_fn()
        t1 = time.perf_counter()
        timings["scoring"] = _ms(t0, t1)

        t0 = time.perf_counter()
        cand = [int(j) for j in np.argsort(S[ui])[::-1] if self.R[ui, j] == 0][:k]
        t1 = time.perf_counter()
        timings["rank_filter"] = _ms(t0, t1)

        t0 = time.perf_counter()
        rows = []
        for j in cand:
            it = self.items[j]
            basis, basis_text, short = self._personal_basis(ui, j)
            rows.append({"item_id": it["item_id"], "title": it["title"], "category": it["category"],
                         "score": round(float(S[ui, j]), 4), "source": "personal", "basis": basis,
                         "basis_text": basis_text, "reason_short": short})
        t1 = time.perf_counter()
        timings["basis_reason"] = _ms(t0, t1)

        t0 = time.perf_counter()
        for row in rows:
            row["reason"] = self.llm.explain(user_id, row["title"], row["reason_short"])
        t1 = time.perf_counter()
        timings["explain_serial"] = _ms(t0, t1)

        t0 = time.perf_counter()
        out = [{"item_id": r["item_id"], "title": r["title"], "category": r["category"],
                "score": r["score"], "source": r["source"], "basis": r["basis"],
                "basis_text": r["basis_text"], "reason": r["reason"]} for r in rows]
        t1 = time.perf_counter()
        timings["assemble"] = _ms(t0, t1)
        total = _ms(t_start, time.perf_counter())
        meta = {"cache_hit": False, "llm_calls": len(rows), "phases_ms": timings,
                "total_ms": total, "version": self.version}
        return (out, meta) if with_meta else out

    # ---------- 统计 ----------
    def stats(self):
        return {"users": len(self.users), "items": len(self.items),
                "interactions": int(self.R.sum()),
                "llm_backend": self.llm.backend, "llm_model": self.llm.model,
                "warm_sec": self.warm_sec,
                "cache_size": len(self.cache), "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses, "cache_version": self.version,
                "audit_count": len(self.audit), "published_count": len(self.published),
                "engine": self.social_meta.get("engine", "ItemKNN")}
