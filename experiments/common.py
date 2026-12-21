"""实验脚本公共工具: 路径、指标、分层切分、ARI、绘图与输出。"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"


def ensure_dirs():
    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)


def write_json(name, obj):
    ensure_dirs()
    path = REPORT_DIR / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_csv(name, rows, fieldnames=None):
    ensure_dirs()
    path = REPORT_DIR / name
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def write_md(name, lines):
    ensure_dirs()
    path = REPORT_DIR / name
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def classification_metrics(y_true, y_pred, labels=None, label_names=None):
    """Accuracy、Macro-F1 与逐类 F1。labels 为空时按 y_true 中出现的类别计算。

    label_names: 可选, 与 labels 等长的可读名称(如标签字符串)。
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(labels) if labels is not None else sorted(set(y_true.tolist()))
    per = {}
    for idx, c in enumerate(labels):
        name = label_names[idx] if label_names is not None else str(c)
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        per[str(name)] = {
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
            "support": int((y_true == c).sum()),
        }
    return {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
        "per_class": per,
    }


def stratified_split(y, ratios=(0.6, 0.2, 0.2), seed=2026):
    """按类别分层切分 train/val/test, 返回三个索引数组(各自升序)。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    parts = [[] for _ in ratios]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        cuts = np.cumsum([int(round(n * r)) for r in ratios[:-1]])
        chunks = np.split(idx, cuts)
        for p, chunk in zip(parts, chunks):
            p.extend(chunk.tolist())
    return tuple(np.array(sorted(p), dtype=int) for p in parts)


def adjusted_rand_index(a, b):
    """调整兰德指数 ARI, 1 表示完全一致, 0 附近表示随机划分。"""
    a, b = list(a), list(b)
    n = len(a)
    if n < 2:
        return 1.0
    from collections import Counter
    comb = lambda k: k * (k - 1) / 2.0  # noqa: E731
    ca, cb, cab = Counter(a), Counter(b), Counter(zip(a, b))
    sa = sum(comb(v) for v in ca.values())
    sb = sum(comb(v) for v in cb.values())
    sab = sum(comb(v) for v in cab.values())
    expected = sa * sb / comb(n)
    max_idx = (sa + sb) / 2.0
    if max_idx == expected:
        return 1.0
    return float((sab - expected) / (max_idx - expected))


def setup_matplotlib():
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt
