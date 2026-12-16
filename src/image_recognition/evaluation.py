"""評估：把機率轉成 6 類中的一類，計算每一類的召回率、精確率與混淆矩陣。"""

from __future__ import annotations

import numpy as np

from image_recognition.data import CLASSES, Sample


def to_labels(probs: np.ndarray) -> list[str]:
    return [CLASSES[i] for i in probs.argmax(1)]


def report(samples: list[Sample], probs: np.ndarray) -> str:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

    pred = to_labels(probs)
    # 多標籤的圖（例如同時是瓶蓋未蓋和 QR碼異常），預測到其中任何一個都算對
    true = [p if p in s.labels else s.primary_label for s, p in zip(samples, pred)]
    p, r, f, n = precision_recall_fscore_support(true, pred, labels=CLASSES, average=None, zero_division=0)
    lines = ["類別        精確率  召回率   F1    張數"]
    lines += [f"{c:<8}  {p[i]:6.3f}  {r[i]:6.3f}  {f[i]:5.3f}  {n[i]:4d}" for i, c in enumerate(CLASSES)]
    acc = np.mean([a == b for a, b in zip(true, pred)])
    lines.append(f"準確率 {acc:.3f}   Macro-F1 {f1_score(true, pred, labels=CLASSES, average='macro', zero_division=0):.3f}")

    is_bad = np.array([t != "good" for t in true])
    pred_bad = np.array([q != "good" for q in pred])
    lines.append(
        f"不良品漏檢率（不良判成 good）{np.mean(~pred_bad[is_bad]):.3f}   "
        f"良品誤殺率（good 判成不良）{np.mean(pred_bad[~is_bad]):.3f}"
    )
    try:
        from sklearn.metrics import roc_auc_score

        lines.append(f"良品/不良 AUROC（用 1 - P(good)）{roc_auc_score(is_bad, 1 - probs[:, 0]):.3f}")
    except ValueError:
        pass

    cm = confusion_matrix(true, pred, labels=CLASSES)
    lines.append("\n混淆矩陣（列 = 真實，欄 = 預測）")
    lines.append(" " * 10 + "".join(f"{c[:4]:>7}" for c in CLASSES))
    lines += [f"{c:<8}" + "".join(f"{v:7d}" for v in row) for c, row in zip(CLASSES, cm)]
    return "\n".join(lines)
