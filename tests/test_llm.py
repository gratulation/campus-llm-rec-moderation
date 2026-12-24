"""大模型审核模块单元测试: 证据定位、JSON 校验、重试与离线降级。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import common as C  # noqa: E402
import data as D  # noqa: E402
import llm_client as LC  # noqa: E402


class TestEvidence(unittest.TestCase):
    SAMPLES = {
        "ad": "低价出售图书馆三楼自习答案，需要的私聊",
        "abuse": "就这也配问食堂二楼新窗口，笑死",
        "privacy": "我把同学手机号放这了，图书馆三楼自习的 138xxxx1234",
        "normal": "求问图书馆三楼自习怎么安排",
    }

    def test_evidence_is_substring_and_covers_cue(self):
        for label, text in self.SAMPLES.items():
            loc = LC.locate_evidence(text, label)
            self.assertTrue(loc["matched"])
            self.assertIn(loc["evidence"], text)
            self.assertEqual(text[loc["evidence_span"][0]:loc["evidence_span"][1]], loc["evidence"])
            self.assertIn(loc["cue"], loc["evidence"])
            self.assertEqual(LC.extract_evidence(text, label), loc["evidence"])

    def test_fallback_without_cue_still_substring(self):
        loc = LC.locate_evidence("今天天气不错", "ad")
        self.assertFalse(loc["matched"])
        self.assertEqual(loc["evidence"], "今天天气不错"[:12])
        self.assertIn(loc["evidence"], "今天天气不错")

    def test_rule_classifier_accuracy_near_label_noise_ceiling(self):
        d = D.load_all(os.path.join(ROOT, "data"))
        texts = d["texts"]
        pred = [LC.rule_classify(t["text"])["label"] for t in texts]
        acc = C.classification_metrics([texts[i]["label"] for i in range(len(texts))], pred)["accuracy"]
        # 8.4% 标注噪声下理论准确率上限约 0.916
        self.assertGreater(acc, 0.88)
        for t, p in zip(texts, pred):
            ev = LC.rule_classify(t["text"])["evidence"]
            self.assertTrue(ev and ev in t["text"])


class TestModerate(unittest.TestCase):
    def test_mock_profile_metadata(self):
        cli = LC.LLMClient(backend="mock")
        self.assertEqual(cli.backend, "mock")
        self.assertEqual(cli.model, "rule-mock-v2")
        self.assertEqual(cli.base_url, "")

    def test_moderate_returns_structured_traceable_json(self):
        cli = LC.LLMClient(backend="mock")
        text = "专业代写，图书馆三楼自习包过"
        res = cli.moderate(text)
        for key in ("label", "confidence", "evidence", "evidence_span", "evidence_valid",
                    "evidence_source", "source", "attempts", "degraded"):
            self.assertIn(key, res)
        self.assertEqual(res["label"], "ad")
        self.assertTrue(res["evidence_valid"])
        self.assertIn(res["evidence"], text)
        self.assertEqual(res["source"], "mock")
        self.assertFalse(res["degraded"])
        self.assertEqual(res["attempts"], 1)

    def test_valid_json_with_hallucinated_evidence_is_regrounded(self):
        cli = LC.LLMClient(backend="mock")
        obj, err = cli._parse_moderation(
            '{"label": "privacy", "confidence": 0.8, "evidence": "原文里根本没有这句话"}',
            "我把同学手机号放这了")
        self.assertIsNone(err)
        self.assertTrue(obj["evidence"] in "我把同学手机号放这了")
        self.assertEqual(obj["evidence_source"], "extracted")

    def test_fenced_json_and_invalid_fields(self):
        cli = LC.LLMClient(backend="mock")
        text = "就这也配问，笑死"
        obj, err = cli._parse_moderation('```json\n{"label":"abuse","confidence":0.9,"evidence":"笑死"}\n```', text)
        self.assertIsNone(err)
        self.assertEqual(obj["label"], "abuse")
        self.assertEqual(obj["evidence_source"], "model")
        for bad in ['{"label":"spam","confidence":0.5,"evidence":""}',
                    '{"label":"ad","confidence":2,"evidence":""}',
                    '{"label":"ad","confidence":"high","evidence":""}',
                    "not json"]:
            obj, err = cli._parse_moderation(bad, text)
            self.assertIsNone(obj)
            self.assertTrue(err)

    def test_malformed_once_retries_and_succeeds(self):
        cli = LC.LLMClient(backend="mock", fault="malformed_once")
        res = cli.moderate("加微信免费领资料")
        self.assertEqual(res["attempts"], 2)
        self.assertFalse(res["degraded"])
        self.assertEqual(res["source"], "mock")
        self.assertEqual(res["label"], "ad")
        self.assertIn(res["evidence"], "加微信免费领资料")
        self.assertEqual([t["ok"] for t in res["trace"]], [False, True])

    def test_malformed_always_degrades_to_offline_rules(self):
        cli = LC.LLMClient(backend="mock", fault="malformed_always")
        res = cli.moderate("专业代写，包过")
        self.assertEqual(res["attempts"], 3)
        self.assertTrue(res["degraded"])
        self.assertEqual(res["source"], "offline_rule")
        self.assertEqual(res["label"], "ad")
        self.assertTrue(res["evidence_valid"])
        self.assertIn(res["evidence"], "专业代写，包过")

    def test_backend_unavailable_degrades_immediately(self):
        cli = LC.LLMClient(backend="mock", fault="unavailable")
        res = cli.moderate("宿舍 3 栋 402 钥匙我配了一把")
        self.assertTrue(res["degraded"])
        self.assertEqual(res["source"], "offline_rule")
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["label"], "privacy")
        self.assertIn(res["evidence"], "宿舍 3 栋 402 钥匙我配了一把")
        self.assertEqual(cli.degraded_calls, 1)

    def test_remote_backend_unreachable_degrades(self):
        cli = LC.LLMClient(backend="deepseek", base_url="http://127.0.0.1:9/v1",
                           api_key="test", fault=None)
        res = cli.moderate("刷单返利日结，学生优先")
        self.assertTrue(res["degraded"])
        self.assertEqual(res["source"], "offline_rule")
        self.assertEqual(res["label"], "ad")
        self.assertGreaterEqual(cli.degraded_calls, 1)


class TestExplain(unittest.TestCase):
    def test_explain_single_and_batch(self):
        cli = LC.LLMClient(backend="mock")
        s = cli.explain("u0001", "内容1", "《课程资料》内容")
        self.assertIn("课程资料", s)
        items = [{"item_id": f"i000{i}", "title": f"内容{i}", "reason": "课程资料"}
                 for i in range(1, 4)]
        out = cli.explain_batch("u0001", items)
        self.assertEqual(set(out), {it["item_id"] for it in items})
        for v in out.values():
            self.assertTrue(v and "课程资料" in v)
        self.assertEqual(cli.calls, 2)


if __name__ == "__main__":
    unittest.main()
