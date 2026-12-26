"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核记录（四页面签闭环）
业务逻辑集中在 app/service.py, 本文件只做参数校验、异常映射与 JSON 响应。
"""
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from service import RecommendService  # noqa: E402

app = FastAPI(title="Campus Rec & Moderation", version="2.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "app" / "static")), name="static")
SERVICE = {"svc": None}


def get_service():
    if SERVICE["svc"] is None:
        audit_path = os.getenv("AUDIT_LOG_PATH") or str(ROOT / "data" / "runtime" / "audit_log.jsonl")
        SERVICE["svc"] = RecommendService.build(ROOT / "data", audit_path=audit_path)
    return SERVICE["svc"]


@app.on_event("startup")
def _warm():
    # 启动时完成模型训练、全量评分与候选预排, 请求阶段不再训练
    get_service()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(ROOT / "app" / "static" / "index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    svc = get_service()
    uid = str(body.get("user_id", "")).strip()
    if uid not in svc.user_index:
        raise HTTPException(404, f"用户不存在: {uid or '(空)'}，请输入 u0001~u0320")
    user = svc.users[svc.user_index[uid]]
    return {"user_id": uid, "name": f"用户{uid[1:]}", "dept": user["dept"],
            "device": user["device"]}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后进入推荐池并持久化审核记录。"""
    svc = get_service()
    if not isinstance(body, dict):
        raise HTTPException(400, "请求体必须是 JSON 对象")
    text = str(body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "内容至少需要 4 个字符")
    if len(text) > 500:
        raise HTTPException(400, "内容过长，最多 500 个字符")
    rec = svc.publish(text)
    return {"audit": rec, "published": rec["published"]}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 未读推荐, 每条附可核验依据 basis 与理由 reason。"""
    svc = get_service()
    try:
        out = svc.recommend(user_id, k=k)
    except KeyError:
        raise HTTPException(404, f"用户不存在: {user_id}")
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    """最近的审核记录（最新在前）。"""
    return get_service().recent_audit(limit)


@app.get("/api/stats")
def stats():
    return get_service().stats()


@app.get("/api/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
