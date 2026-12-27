"""FastAPI 接口测试: 登录/发布/推荐流/审核记录四页面闭环与异常处理。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "app", ROOT / "ml"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fastapi.testclient import TestClient  # noqa: E402


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["LLM_BACKEND"] = "mock"
        os.environ["AUDIT_LOG_PATH"] = str(Path(cls.tmp.name) / "audit.jsonl")
        import main  # noqa: E402
        cls.main = main
        main.SERVICE["svc"] = None
        cls.client = TestClient(main.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmp.cleanup()

    def test_index_and_health(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("校园社群", r.text)
        for token in ('role="tablist"', "page-login", "page-publish", "page-feed", "page-audit",
                      "核验依据", "aria-live"):
            self.assertIn(token, r.text)
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")

    def test_login(self):
        r = self.client.post("/api/login", json={"user_id": "u0001"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["user_id"], "u0001")
        self.assertIn("dept", r.json())
        r = self.client.post("/api/login", json={"user_id": "u9999"})
        self.assertEqual(r.status_code, 404)

    def test_recommend_flow_and_errors(self):
        r = self.client.get("/api/recommend", params={"user_id": "u0020", "k": 10})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(len(data), 10)
        for x in data:
            self.assertIn("basis", x)
            self.assertIn("basis_text", x)
            self.assertTrue(x["reason"])
            self.assertIn(x["source"], ("personal", "published"))
        r_again = self.client.get("/api/recommend", params={"user_id": "u0020", "k": 10})
        self.assertEqual([x["item_id"] for x in r_again.json()], [x["item_id"] for x in data])
        r2 = self.client.get("/api/recommend", params={"user_id": "u0020", "k": 5})
        self.assertEqual(len(r2.json()), 5)
        self.assertEqual(self.client.get("/api/recommend", params={"user_id": "u9999"}).status_code, 404)
        stats = self.client.get("/api/stats").json()
        self.assertGreaterEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["llm_model"], "rule-mock-v2")

    def test_publish_validation_and_audit_loop(self):
        self.assertEqual(self.client.post("/api/publish", json={"text": "abc"}).status_code, 400)
        self.assertEqual(self.client.post("/api/publish", json={"text": "x" * 501}).status_code, 400)

        r = self.client.post("/api/publish", json={"text": "专业代写，课程论文包过"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["published"])
        self.assertEqual(body["audit"]["label"], "ad")
        self.assertIn(body["audit"]["evidence"], "专业代写，课程论文包过")

        r = self.client.post("/api/publish", json={"text": "今晚七点图书馆三楼自习，有人一起吗"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["published"])

        audit = self.client.get("/api/audit", params={"limit": 5}).json()
        self.assertEqual(audit[0]["text"], "今晚七点图书馆三楼自习，有人一起吗")
        self.assertTrue(audit[0]["published"])
        for rec in audit:
            self.assertIn(rec["evidence"], rec["text"])

        feed = self.client.get("/api/recommend", params={"user_id": "u0021", "k": 10}).json()
        self.assertEqual(len(feed), 10)
        self.assertEqual(feed[0]["source"], "published")
        self.assertIn("今晚七点", feed[0]["title"])
        self.assertGreaterEqual(sum(1 for x in feed if x["source"] == "published"), 1)
        self.assertEqual(sum(1 for x in feed if x["source"] == "personal")
                         + sum(1 for x in feed if x["source"] == "published"), 10)


if __name__ == "__main__":
    unittest.main()
