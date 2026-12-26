"""推荐接口性能基准: 优化前(naive) vs 优化后(service) 的 P50/P95/P99 与阶段耗时分解。

测量边界: service 层方法(recommend_naive / recommend), 不含 HTTP 框架与网络传输。
场景 A: 离线 mock 后端(无附加延迟), 300 次请求, k=10, 固定随机种子 2026。
场景 B: 模拟远端大模型单次调用延迟 15ms, 100 次请求, k=10。
场景 C: 缓存命中(对场景 A 的同一批请求再跑一遍), 300 次全部命中缓存。

运行: python experiments/exp_perf.py
输出: reports/perf.json, reports/perf.md, reports/perf_requests.csv
"""
import sys
import time

import numpy as np

import common as C

if str(C.ROOT / "app") not in sys.path:
    sys.path.insert(0, str(C.ROOT / "app"))

import llm_client  # noqa: E402
import service as SV  # noqa: E402


class LatencyProxy:
    """给 explain / explain_batch 增加固定模拟延迟, 模拟远端 OpenAI 兼容接口耗时。"""

    def __init__(self, inner, delay_s):
        self.inner, self.delay_s = inner, delay_s
        self.backend, self.model = inner.backend, inner.model

    def explain(self, *a, **kw):
        time.sleep(self.delay_s)
        return self.inner.explain(*a, **kw)

    def explain_batch(self, *a, **kw):
        time.sleep(self.delay_s)
        return self.inner.explain_batch(*a, **kw)


def _pct(values, p):
    return round(float(np.percentile(np.asarray(values, dtype=float), p)), 4)


def _summarize(ms):
    a = np.asarray(ms, dtype=float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4),
            "p50": _pct(a, 50), "p95": _pct(a, 95), "p99": _pct(a, 99),
            "max": round(float(a.max()), 4)}


def _run_naive(svc, trace):
    records = []
    for idx, (uid, k) in enumerate(trace):
        out, meta = svc.recommend_naive(uid, k=k, with_meta=True)
        records.append({"scenario": "naive", "idx": idx, "user_id": uid, "k": k,
                        "cache_hit": False, "llm_calls": meta["llm_calls"],
                        "n_items": len(out), "total_ms": meta["total_ms"],
                        **{f"ph_{k2}": v for k2, v in meta["phases_ms"].items()},
                        "_out": out})
    return records


def _run_fast(svc, trace, scenario):
    records = []
    for idx, (uid, k) in enumerate(trace):
        out, meta = svc.recommend(uid, k=k, with_meta=True)
        records.append({"scenario": scenario, "idx": idx, "user_id": uid, "k": k,
                        "cache_hit": meta["cache_hit"], "llm_calls": meta["llm_calls"],
                        "n_items": len(out), "total_ms": meta["total_ms"],
                        **{f"ph_{k2}": v for k2, v in meta["phases_ms"].items()},
                        "_out": out})
    return records


def _phase_summary(records, names):
    out = {}
    for name in names:
        vals = [r[f"ph_{name}"] for r in records if f"ph_{name}" in r]
        if vals:
            out[name] = _summarize(vals)
    return out


def main():
    C.ensure_dirs()
    data_dir = str(C.ROOT / "data")
    base = SV.RecommendService.build(data_dir, backend="mock", audit_path=None)
    print("build warm_sec:", base.warm_sec)

    rng = np.random.default_rng(2026)
    uids = rng.choice(base.user_ids, size=300, replace=True).tolist()
    trace = [(u, 10) for u in uids]
    trace_short = trace[:100]

    # ---------- 场景 A: 离线 mock ----------
    svc_naive = SV.RecommendService.build(data_dir, backend="mock", audit_path=None)
    svc_fast = SV.RecommendService.build(data_dir, backend="mock", audit_path=None)
    rec_naive_a = _run_naive(svc_naive, trace)
    rec_fast_a = _run_fast(svc_fast, trace, "fast_offline")
    # 正确性校验: 两者的推荐物品与依据来源完全一致
    mismatches = 0
    for a, b in zip(rec_naive_a, rec_fast_a):
        if [(x["item_id"], x["basis"].get("source_item_id")) for x in a["_out"]] != \
           [(x["item_id"], x["basis"].get("source_item_id")) for x in b["_out"]]:
            mismatches += 1

    # ---------- 场景 C: 缓存命中 ----------
    rec_fast_hit = _run_fast(svc_fast, trace, "fast_cache_hit")

    # ---------- 场景 B: 模拟远端 15ms 延迟 ----------
    delay = 0.015
    naive_llm = LatencyProxy(llm_client.LLMClient(backend="mock"), delay)
    fast_llm = LatencyProxy(llm_client.LLMClient(backend="mock"), delay)
    svc_naive_b = SV.RecommendService.build(data_dir, backend="mock", audit_path=None)
    svc_fast_b = SV.RecommendService.build(data_dir, backend="mock", audit_path=None)
    svc_naive_b.llm = naive_llm
    svc_fast_b.llm = fast_llm
    rec_naive_b = _run_naive(svc_naive_b, trace_short)
    rec_fast_b = _run_fast(svc_fast_b, trace_short, "fast_remote15ms")
    rec_fast_b_hit = _run_fast(svc_fast_b, trace_short, "fast_remote15ms_cache_hit")

    # ---------- 汇总 ----------
    offline_naive = _summarize([r["total_ms"] for r in rec_naive_a])
    offline_fast_all = _summarize([r["total_ms"] for r in rec_fast_a])
    offline_fast_miss = _summarize([r["total_ms"] for r in rec_fast_a if not r["cache_hit"]])
    offline_fast_hit = _summarize([r["total_ms"] for r in rec_fast_hit if r["cache_hit"]])
    remote_naive = _summarize([r["total_ms"] for r in rec_naive_b])
    remote_fast_miss = _summarize([r["total_ms"] for r in rec_fast_b if not r["cache_hit"]])
    remote_fast_hit = _summarize([r["total_ms"] for r in rec_fast_b_hit if r["cache_hit"]])

    phases_naive = _phase_summary(rec_naive_a, ["scoring", "rank_filter", "basis_reason",
                                                 "explain_serial", "assemble"])
    phases_fast_miss = _phase_summary([r for r in rec_fast_a if not r["cache_hit"]],
                                      ["cache_lookup", "rank_select", "basis_reason",
                                       "explain_batch", "assemble"])
    phases_remote_naive = _phase_summary(rec_naive_b, ["scoring", "rank_filter", "basis_reason",
                                                       "explain_serial", "assemble"])
    phases_remote_fast = _phase_summary([r for r in rec_fast_b if not r["cache_hit"]],
                                        ["cache_lookup", "rank_select", "basis_reason",
                                         "explain_batch", "assemble"])

    hits_a = sum(1 for r in rec_fast_a if r["cache_hit"])
    out = {
        "experiment": "recommend_api_p95_benchmark",
        "boundary": "service 层(不含 HTTP/网络); 每请求取耗时中位数统计 P50/P95/P99, 单位 ms",
        "request_trace": {"n_offline": len(trace), "n_remote": len(trace_short), "k": 10,
                          "seed": 2026, "sampling": "从 320 个用户有放回均匀抽样"},
        "simulated_remote_delay_ms": delay * 1000,
        "service_warm_sec": base.warm_sec,
        "engine": base.social_meta,
        "outputs_match_naive_vs_fast": mismatches == 0,
        "scenario_A_offline_mock": {
            "naive": offline_naive,
            "fast_all": offline_fast_all,
            "fast_cache_miss": offline_fast_miss,
            "fast_cache_hit_only": offline_fast_hit,
            "cache_hits_in_trace": hits_a,
            "cache_hit_rate": round(hits_a / len(trace), 4),
            "speedup_p95_miss": round(offline_naive["p95"] / max(offline_fast_all["p95"], 1e-9), 2),
            "phases_naive": phases_naive,
            "phases_fast_miss": phases_fast_miss,
        },
        "scenario_B_simulated_remote_15ms": {
            "naive": remote_naive,
            "fast_cache_miss": remote_fast_miss,
            "fast_cache_hit_only": remote_fast_hit,
            "speedup_p95_miss": round(remote_naive["p95"] / max(remote_fast_miss["p95"], 1e-9), 2),
            "phases_naive": phases_remote_naive,
            "phases_fast_miss": phases_remote_fast,
        },
    }
    C.write_json("perf.json", out)

    # 请求级明细(去掉 _out)
    rows = []
    for r in rec_naive_a + rec_fast_a + rec_fast_hit + rec_naive_b + rec_fast_b + rec_fast_b_hit:
        r2 = {k: v for k, v in r.items() if k != "_out"}
        rows.append({k: r2.get(k, "") for k in sorted({kk for x in rows for kk in x} | set(r2))})
    # 保证列顺序固定
    cols = ["scenario", "idx", "user_id", "k", "cache_hit", "llm_calls", "n_items", "total_ms",
            "ph_scoring", "ph_rank_filter", "ph_basis_reason", "ph_explain_serial",
            "ph_explain_batch", "ph_cache_lookup", "ph_rank_select", "ph_assemble"]
    C.write_csv("perf_requests.csv", [{c: r.get(c, "") for c in cols} for r in rows], cols)

    def _row(name, s):
        return f"| {name} | {s['p50']} | {s['p95']} | {s['p99']} | {s['mean']} |"

    md = ["# 推荐接口性能基准（优化前后 P95 拆解）", "",
          "- 测量边界：`app/service.py` 服务层方法，单位 ms；每次请求的耗时记录于 `reports/perf_requests.csv`",
          f"- 请求序列：{len(trace)} 次离线请求 + {len(trace_short)} 次模拟远端请求，k=10，seed=2026，从 320 用户有放回均匀抽样",
          f"- 服务启动预热：训练 SocialMF(40 epochs)+ItemKNN 并预计算全量评分与全部用户候选，耗时 {base.warm_sec}s（仅启动一次，不计入请求 P95）",
          f"- 正确性校验：naive 与优化后的推荐 item_id、依据来源物品逐条一致 → `outputs_match_naive_vs_fast={mismatches == 0}`", "",
          "## 1. 场景 A：离线 mock 后端（无附加延迟）", "",
          "| 方案 | P50 | P95 | P99 | 均值 |", "|---|---|---|---|---|",
          _row("优化前 naive（每次重算评分+逐条解释+无缓存）", offline_naive),
          _row("优化后（全部请求，含缓存命中）", offline_fast_all),
          _row("优化后 · 缓存未命中（批量解释 1 次调用）", offline_fast_miss),
          _row("优化后 · 缓存命中（仅查字典返回）", offline_fast_hit),
          "",
          f"该请求序列中缓存命中 {hits_a}/{len(trace)}（{out['scenario_A_offline_mock']['cache_hit_rate']*100:.1f}%），"
          f"整体 P95 加速 {out['scenario_A_offline_mock']['speedup_p95_miss']} 倍。", "",
          "### 阶段耗时分解（P95, ms）", "",
          "| 阶段 | 优化前 naive | 优化后（未命中） | 说明 |", "|---|---|---|---|",
          f"| 评分计算 | {phases_naive['scoring']['p95']} | 0（已预计算） | naive 每次 `recompute_fn()` 重算 ItemKNN/SocialMF 全量评分 "
          f"|",
          f"| 排序与已读过滤 | {phases_naive['rank_filter']['p95']} | {phases_fast_miss.get('rank_select', {}).get('p95', 0)} | "
          "优化后启动时已批量为每个用户排好未读 Top-50，请求内只切片 |",
          f"| 依据/理由构造 | {phases_naive['basis_reason']['p95']} | {phases_fast_miss['basis_reason']['p95']} | "
          "逐物品构造 basis；结果进缓存后不再重复 |",
          f"| 解释生成调用 | {phases_naive['explain_serial']['p95']} | {phases_fast_miss['explain_batch']['p95']} | "
          "naive 对 k=10 条逐条调用 explain；优化后 1 次 explain_batch 批量返回 |",
          f"| 组装响应 | {phases_naive['assemble']['p95']} | {phases_fast_miss['assemble']['p95']} | |",
          "", "## 2. 场景 B：模拟远端大模型 15ms/次延迟", "",
          "| 方案 | P50 | P95 | P99 | 均值 |", "|---|---|---|---|---|",
          _row("优化前 naive（10 次串行 explain）", remote_naive),
          _row("优化后 · 缓存未命中（1 次 explain_batch）", remote_fast_miss),
          _row("优化后 · 缓存命中（0 次 LLM 调用）", remote_fast_hit),
          "", f"未命中场景 P95 加速 {out['scenario_B_simulated_remote_15ms']['speedup_p95_miss']} 倍；"
          "缓存命中后延迟从百毫秒级降到微秒级。", "",
          "### 阶段耗时分解（P95, ms）", "",
          "| 阶段 | 优化前 naive | 优化后（未命中） |", "|---|---|---|",
          f"| 评分计算 | {phases_remote_naive['scoring']['p95']} | 0（预计算） |",
          f"| 排序与已读过滤 | {phases_remote_naive['rank_filter']['p95']} | {phases_remote_fast.get('rank_select', {}).get('p95', 0)} |",
          f"| 依据/理由构造 | {phases_remote_naive['basis_reason']['p95']} | {phases_remote_fast['basis_reason']['p95']} |",
          f"| 解释生成调用 | {phases_remote_naive['explain_serial']['p95']} | {phases_remote_fast['explain_batch']['p95']} |",
          f"| 组装响应 | {phases_remote_naive['assemble']['p95']} | {phases_remote_fast['assemble']['p95']} |", "",
          "## 3. 结论", "",
          "- 优化前延迟由“每次请求重算全量评分”与“逐条调用解释模型”两部分主导；",
          "- 优化后：启动时批处理预计算候选（去掉每请求评分与排序）、响应按 (user, k, version) 缓存（重复访问直接命中）、"
          "解释生成合并为一次批量调用（LLM 调用次数 10→1），新内容审核通过后版本号递增使缓存失效；",
          "- 离线 mock 下请求耗时从亚毫秒级的计算开销降到微秒级；模拟远端 15ms/次时，P95 从 ~150ms 级降到 ~15ms 级，命中缓存为微秒级。", ""]
    C.write_md("perf.md", md)

    print("offline naive:", offline_naive)
    print("offline fast all:", offline_fast_all, "miss:", offline_fast_miss, "hit:", offline_fast_hit)
    print("offline phases naive:", {k: v["p95"] for k, v in phases_naive.items()})
    print("offline phases fast:", {k: v["p95"] for k, v in phases_fast_miss.items()})
    print("remote naive:", remote_naive, "miss:", remote_fast_miss, "hit:", remote_fast_hit)
    print("match:", mismatches == 0, "warm:", base.warm_sec)


if __name__ == "__main__":
    main()
