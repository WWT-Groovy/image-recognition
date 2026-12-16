"""評估：把機率轉成 6 類中的一類，計算每一類的召回率、精確率與混淆矩陣。"""

from __future__ import annotations

import numpy as np

from image_recognition.data import CLASSES, Sample


def to_labels(probs: np.ndarray) -> list[str]:
    return [CLASSES[i] for i in probs.argmax(1)]


def _true_pred(samples: list[Sample], probs: np.ndarray) -> tuple[list[str], list[str]]:
    pred = to_labels(probs)
    # 多標籤的圖（例如同時是瓶蓋未蓋和 QR碼異常），預測到其中任何一個都算對
    true = [p if p in s.labels else s.primary_label for s, p in zip(samples, pred)]
    return true, pred


def compute_metrics(samples: list[Sample], probs: np.ndarray) -> dict[str, float]:
    """回傳可以拿來跨種子平均的數字。"""
    from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

    true, pred = _true_pred(samples, probs)
    _, r, _, _ = precision_recall_fscore_support(true, pred, labels=CLASSES, average=None, zero_division=0)
    is_bad = np.array([t != "good" for t in true])
    pred_bad = np.array([q != "good" for q in pred])
    m = {
        "accuracy": float(np.mean([a == b for a, b in zip(true, pred)])),
        "macro_f1": float(f1_score(true, pred, labels=CLASSES, average="macro", zero_division=0)),
        "miss_rate": float(np.mean(~pred_bad[is_bad])) if is_bad.any() else float("nan"),
        "false_alarm": float(np.mean(pred_bad[~is_bad])) if (~is_bad).any() else float("nan"),
    }
    try:
        m["auroc"] = float(roc_auc_score(is_bad, 1 - probs[:, 0]))
    except ValueError:
        m["auroc"] = float("nan")
    m.update({f"recall_{c}": float(r[i]) for i, c in enumerate(CLASSES)})
    return m


def report(samples: list[Sample], probs: np.ndarray) -> str:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    true, pred = _true_pred(samples, probs)
    m = compute_metrics(samples, probs)
    p, r, f, n = precision_recall_fscore_support(true, pred, labels=CLASSES, average=None, zero_division=0)
    lines = ["類別        精確率  召回率   F1    張數"]
    lines += [f"{c:<8}  {p[i]:6.3f}  {r[i]:6.3f}  {f[i]:5.3f}  {n[i]:4d}" for i, c in enumerate(CLASSES)]
    lines.append(f"準確率 {m['accuracy']:.3f}   Macro-F1 {m['macro_f1']:.3f}")
    lines.append(f"不良品漏檢率（不良判成 good）{m['miss_rate']:.3f}   良品誤殺率（good 判成不良）{m['false_alarm']:.3f}")
    lines.append(f"良品/不良 AUROC（用 1 - P(good)）{m['auroc']:.3f}")

    cm = confusion_matrix(true, pred, labels=CLASSES)
    lines.append("\n混淆矩陣（列 = 真實，欄 = 預測）")
    lines.append(" " * 10 + "".join(f"{c[:4]:>7}" for c in CLASSES))
    lines += [f"{c:<8}" + "".join(f"{v:7d}" for v in row) for c, row in zip(CLASSES, cm)]
    return "\n".join(lines)
