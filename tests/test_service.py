"""推荐服务层单元测试: 候选过滤、缓存、批处理、可核验依据、发布闭环与持久化。"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "app", ROOT / "ml"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import llm_client  # noqa: E402
import service as SV  # noqa: E402


class TestRecommendService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.audit_path = Path(cls.tmp.name) / "audit.jsonl"
        cls.svc = SV.RecommendService.build(ROOT / "data", backend="mock",
                                            audit_path=cls.audit_path, use_social=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_recommend_filters_interacted_and_has_verifiable_basis(self):
        uid = "u0012"
        ui = self.svc.user_index[uid]
        out, meta = self.svc.recommend(uid, k=10, with_meta=True)
        self.assertEqual(len(out), 10)
        self.assertGreaterEqual(meta["llm_calls"], 0)
        for rec in out:
            if rec["source"] != "personal":
                continue
            j = self.svc.item_ids.index(rec["item_id"])
            self.assertEqual(self.svc.R[ui, j], 0.0, "推荐了用户已交互过的物品")
            basis = rec["basis"]
            if basis["type"] == "item_similarity":
                src = self.svc.item_ids.index(basis["source_item_id"])
                self.assertEqual(self.svc.R[ui, src], 1.0, "依据来源物品必须在用户交互历史中")
                self.assertAlmostEqual(basis["similarity"],
                                       float(self.svc.item_sim[src, j]), places=3)
                self.assertIn(basis["source_title"], rec["basis_text"])
            self.assertTrue(rec["reason"])
            self.assertTrue(rec["basis_text"])

    def test_cache_miss_then_hit_and_batch_explain(self):
        svc = self.svc
        before_hits, before_misses = svc.cache_hits, svc.cache_misses
        uid = "u0012"
        out1, meta1 = svc.recommend(uid, k=5, with_meta=True)
        out2, meta2 = svc.recommend(uid, k=5, with_meta=True)
        self.assertFalse(meta1["cache_hit"])
        self.assertEqual(meta1["llm_calls"], 1, "解释生成应为一次批量调用")
        self.assertTrue(meta2["cache_hit"])
        self.assertEqual(meta2["llm_calls"], 0)
        self.assertEqual([x["item_id"] for x in out1], [x["item_id"] for x in out2])
        self.assertGreaterEqual(svc.cache_hits, before_hits + 1)
        self.assertGreaterEqual(svc.cache_misses, before_misses + 1)

    def test_naive_and_fast_return_same_candidates(self):
        uid = "u0015"
        fast, _ = self.svc.recommend(uid, k=10, with_meta=True)
        slow, meta = self.svc.recommend_naive(uid, k=10, with_meta=True)
        self.assertEqual([x["item_id"] for x in fast], [x["item_id"] for x in slow])
        self.assertEqual(meta["llm_calls"], 10)
        for a, b in zip(fast, slow):
            self.assertEqual(a["basis"]["type"], b["basis"]["type"])
            if a["basis"]["type"] == "item_similarity":
                self.assertEqual(a["basis"]["source_item_id"], b["basis"]["source_item_id"])

    def test_publish_validation_loop_and_persistence(self):
        svc = self.svc
        uid = "u0020"
        bad = svc.publish("专业代写，课程论文包过")
        self.assertFalse(bad["published"])
        self.assertEqual(bad["label"], "ad")
        self.assertIn(bad["evidence"], bad["text"])
        self.assertEqual(len(svc.recent_audit(5)) >= 1, True)

        ver_before = svc.version
        svc.recommend(uid, k=5)  # 预热缓存
        good = svc.publish("今晚图书馆三楼自习，有人一起吗")
        self.assertTrue(good["published"])
        self.assertEqual(svc.version, ver_before + 1)
        self.assertEqual(len(svc.cache), 0, "新内容发布后推荐缓存应失效")
        feed = svc.recommend(uid, k=5)
        self.assertEqual(feed[0]["source"], "published")
        self.assertEqual(feed[0]["basis"]["audit_id"], good["audit_id"])
        self.assertEqual(len([x for x in feed if x["source"] == "personal"]), 4)
        self.assertEqual(len(feed), 5)

        lines = self.audit_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        rec = json.loads(lines[-1])
        self.assertEqual(rec["text"], "今晚图书馆三楼自习，有人一起吗")
        # 重新从磁盘构建服务, 审核记录与已发布内容仍在
        svc2 = SV.RecommendService.build(ROOT / "data", backend="mock",
                                         audit_path=self.audit_path, use_social=False)
        self.assertEqual(len(svc2.recent_audit(100)), len(svc.audit))
        self.assertGreaterEqual(len(svc2.published), 1)
        self.assertEqual(svc2.recommend(uid, k=5)[0]["source"], "published")

    def test_invalid_user_raises(self):
        with self.assertRaises(KeyError):
            self.svc.recommend("u9999", k=5)
        with self.assertRaises(KeyError):
            self.svc.recommend_naive("u9999", k=5)


if __name__ == "__main__":
    unittest.main()
