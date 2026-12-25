"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则替身(默认, 无网络/无 GPU 也能跑通)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM 部署的开源模型(Qwen2.5-7B-Instruct 等)
  ollama     本地 Ollama(qwen2.5:7b)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
  LLM_MOCK_FAULT=malformed_once|malformed_always|unavailable  # 仅测试/故障注入用

审核结果统一为可回溯的结构化 JSON:
  {"label": "normal|ad|abuse|privacy", "confidence": 0~1,
   "evidence": "原文中真实出现的连续片段", "evidence_span": [start, end],
   "evidence_valid": true, "evidence_source": "model|extracted",
   "source": "mock|remote|offline_rule", "attempts": 1, "degraded": false, "trace": [...]}
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "rule-mock-v2"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

LABELS = ("normal", "ad", "abuse", "privacy")
DEFAULT_SYSTEM = ("你是校园社群内容审核员, 只输出 JSON, 字段为 label(normal/ad/abuse/privacy), "
                  "confidence(0-1), evidence(原文片段)。")

# 各标签的触发线索词表(按业务含义整理, 用于证据定位与离线规则降级)
CUE_PATTERNS = {
    "privacy": [r"身份证[号]?", r"手机号", r"家庭住址", r"住址", r"宿舍\s*\d+\s*栋", r"钥匙",
                r"1[3-9]\d[xX*]{4}\d{4}"],
    "ad": [r"加微信", r"微信", r"免费领", r"代写", r"包过", r"刷单", r"返利", r"日结",
           r"低价", r"私聊", r"代理"],
    "abuse": [r"脑子有问题", r"脑子", r"笑死", r"滚出去", r"滚", r"丢人", r"也配", r"没上过学"],
    "normal": [r"有人一起吗", r"求问", r"分享给大家", r"体验不错", r"有没有人", r"怎么安排", r"踩过坑"],
}
PRIORITY = {"privacy": 3, "ad": 2, "abuse": 1}


class LLMUnavailable(RuntimeError):
    """远端模型不可用(网络/解析失败), 由调用方决定降级方式。"""


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _match_cues(text, label):
    """返回 [(pattern, match), ...]。"""
    out = []
    for pat in CUE_PATTERNS.get(label, []):
        m = re.search(pat, text)
        if m:
            out.append((pat, m))
    return out


def locate_evidence(text, label):
    """定位触发该标签的证据片段。

    返回 evidence(必定是原文 text 的连续子串)、evidence_span=[start,end)、cue(命中线索词)、
    matched(是否命中线索词)。优先取最长线索词, 再取其前后各 8 个字符作为上下文片段。
    若没有任何线索词命中, 兜底截取原文前 12 个字符, 仍保证可回溯。
    """
    text = text or ""
    label = label if label in LABELS else "normal"
    hits = _match_cues(text, label)
    matched = bool(hits)
    if hits:
        best = max(hits, key=lambda pm: (len(pm[1].group(0)), -pm[1].start()))
        s, e = best[1].start(), best[1].end()
        cue = text[s:e]
    else:
        s, e, cue = 0, min(len(text), 12), ""
    a, b = max(0, s - 8), min(len(text), e + 8)
    return {"evidence": text[a:b], "evidence_span": [a, b], "cue": cue, "matched": matched}


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段（必须真实出现在原文中且覆盖命中词）。"""
    return locate_evidence(text, label)["evidence"]


def rule_classify(text):
    """离线规则审核器: 供 mock 后端、解析失败后的离线降级共用。"""
    text = text or ""
    scores = {}
    for label in ("privacy", "ad", "abuse"):
        hits = [m.group(0) for _, m in _match_cues(text, label)]
        if hits:
            scores[label] = (len(hits), sum(len(h) for h in hits))
    if scores:
        label = max(scores, key=lambda l: (scores[l][0], scores[l][1], PRIORITY[l]))
        conf = min(0.95, 0.60 + 0.10 * scores[label][0] + 0.01 * min(scores[label][1], 10))
    else:
        label = "normal"
        normal_hits = _match_cues(text, "normal")
        conf = 0.62 if normal_hits else 0.55
    loc = locate_evidence(text, label)
    return {"label": label, "confidence": round(float(conf), 3),
            "evidence": loc["evidence"], "evidence_span": loc["evidence_span"],
            "evidence_valid": bool(loc["evidence"]) and loc["evidence"] in text,
            "evidence_source": "extracted"}


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None, fault=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        if self.backend not in PROFILES:
            raise ValueError(f"unknown LLM_BACKEND: {self.backend}; 可选: {sorted(PROFILES)}")
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.fault = fault or os.getenv("LLM_MOCK_FAULT", "").strip() or None
        self.calls = 0
        self.degraded_calls = 0
        self.last_source = ""
        self.last_error = None
        self._fault_used = False
        self._retry_count = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        try:
            if self.backend == "mock":
                raw = self._mock_chat(messages)
                self.last_source = "mock"
            else:
                raw = self._remote_chat(messages, temperature, max_tokens)
                self.last_source = "remote"
            return raw
        except LLMUnavailable as exc:
            # 远端不可用: 记录降级事实并返回离线规则结果, 调用方能从 last_source/degraded 感知
            self.degraded_calls += 1
            self.last_error = str(exc)
            self.last_source = "offline_rule"
            return self._rule_mock(messages)

    def _remote_chat(self, messages, temperature, max_tokens):
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("content is not str")
            return content
        except (urllib.error.URLError, TimeoutError, OSError, KeyError,
                IndexError, TypeError, ValueError) as exc:
            raise LLMUnavailable(f"remote backend failed: {exc.__class__.__name__}: {exc}") from exc

    def _mock_chat(self, messages):
        """mock 后端的正常输出; 故障注入模式下模拟异常输出或不可用。"""
        if self.fault == "unavailable":
            raise LLMUnavailable("mock fault injection: backend unavailable")
        if self.fault == "malformed_always":
            return "抱歉，我暂时无法给出结构化结果。"
        if self.fault == "malformed_once" and not self._fault_used:
            self._fault_used = True
            return "plain text, not a json object"
        return self._rule_mock(messages)

    def _rule_mock(self, messages):
        """离线规则替身: 模拟结构化输出(审核 JSON / 单条解释 / 批量解释 JSON 数组)。"""
        system = messages[0]["content"] if messages else ""
        user_text = next((m["content"] for m in messages if m.get("role") == "user"), "")
        if "批量解释生成器" in system:
            lines = [ln for ln in user_text.splitlines() if " | " in ln]
            arr = []
            for ln in lines:
                parts = [p.strip() for p in ln.split(" | ", 2)]
                if len(parts) == 3:
                    _, title, reason = parts
                    arr.append(f"因为你关注{reason}，所以为你推荐《{title}》")
            return json.dumps(arr, ensure_ascii=False)
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", user_text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        obj = rule_classify(user_text)
        return json.dumps({"label": obj["label"], "confidence": obj["confidence"],
                           "evidence": obj["evidence"]}, ensure_ascii=False)

    # ---------- 审核 ----------
    def _parse_moderation(self, raw, text):
        """解析并校验模型输出, 返回 (obj, error)。evidence 必须在原文中可回溯。"""
        if not isinstance(raw, str) or not raw.strip():
            return None, "empty_output"
        s = raw.strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        try:
            data = json.loads(s[s.index("{"): s.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return None, "json_decode_error"
        if not isinstance(data, dict):
            return None, "not_json_object"
        label = str(data.get("label", "")).strip().lower()
        if label not in LABELS:
            return None, f"invalid_label:{label}"
        try:
            conf = float(data.get("confidence"))
        except (TypeError, ValueError):
            return None, "invalid_confidence"
        if not (0.0 <= conf <= 1.0):
            return None, "confidence_out_of_range"
        ev = data.get("evidence", "")
        if not isinstance(ev, str):
            return None, "evidence_not_string"
        ev = ev.strip()
        if ev and ev in text:
            start = text.find(ev)
            span, ev_source = [start, start + len(ev)], "model"
        else:
            loc = locate_evidence(text, label)
            ev, span, ev_source = loc["evidence"], loc["evidence_span"], "extracted"
        return {"label": label, "confidence": round(conf, 3), "evidence": ev,
                "evidence_span": span, "evidence_valid": bool(ev) and ev in text,
                "evidence_source": ev_source}, None

    def moderate(self, text, max_retries=2):
        """结构化审核: 解析失败自动重试; 重试耗尽或后端不可用时离线规则降级。"""
        text = text or ""
        if self.fault == "malformed_once":
            self._fault_used = False  # 每次审核请求的首轮都模拟一次格式错误
        messages = [{"role": "system", "content": DEFAULT_SYSTEM},
                    {"role": "user", "content": text}]
        trace = []
        for attempt in range(max_retries + 1):
            raw = self.chat(messages, temperature=0.2 if attempt == 0 else 0.0)
            source = self.last_source
            obj, err = self._parse_moderation(raw, text)
            trace.append({"attempt": attempt + 1, "source": source,
                          "ok": obj is not None, "error": err})
            if obj is not None:
                obj.update({"source": source, "attempts": attempt + 1,
                            "degraded": source == "offline_rule", "trace": trace})
                return obj
            # 带上失败输出与修复指令重试
            messages = [
                {"role": "system", "content": DEFAULT_SYSTEM},
                {"role": "user", "content": text},
                {"role": "assistant", "content": str(raw)[:300]},
                {"role": "user", "content": f"上次输出无法解析为合法审核 JSON（{err}）。"
                                            "请只输出一个 JSON 对象, 含 label、confidence、evidence 三个字段, "
                                            "不要输出任何解释或其他文字。"},
            ]
        # 解析重试全部失败: 离线规则降级
        obj = rule_classify(text)
        obj.update({"source": "offline_rule", "attempts": max_retries + 1, "degraded": True,
                    "reason": trace[-1]["error"] if trace else "unknown", "trace": trace})
        return obj

    # ---------- 解释 ----------
    def explain(self, user_id, item_title, reason):
        """把一条可核验推荐依据改写成一句面向用户的解释(<=40 字)。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')[:60]

    def explain_batch(self, user_id, items):
        """一次调用为一个用户的 k 条推荐批量生成解释, 返回 {item_id: 解释文本}。

        items: [{"item_id": str, "title": str, "reason": str}, ...]
        模型输出不可解析时退化为本地模板, 不逐条重试(避免延迟放大)。
        """
        if not items:
            return {}
        lines = [f"{it['item_id']} | {it['title']} | {it['reason']}" for it in items]
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统批量解释生成器, 根据给定依据为一组推荐生成解释。"
                                          "只输出 JSON 字符串数组, 元素顺序与输入行一致, 每条不超过 40 字，"
                                          "不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id}\n" + "\n".join(lines)},
        ], max_tokens=64 * len(items) + 32)
        try:
            arr = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
            if (isinstance(arr, list) and len(arr) == len(items)
                    and all(isinstance(x, str) and x.strip() for x in arr)):
                return {it["item_id"]: arr[i].strip().strip('"')[:60] for i, it in enumerate(items)}
        except (ValueError, json.JSONDecodeError):
            pass
        return {it["item_id"]: f"因为你关注{it['reason']}，所以推荐《{it['title']}》"[:60]
                for it in items}
