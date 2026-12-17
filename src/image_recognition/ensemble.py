"""結合多個方法：每一類交給表現最好的方法判斷。

規則（依序）：
1. 空管規則判定為空管 → 水量異常。
2. PatchCore 預測的是它負責的類別（預設 QR碼異常、瓶身破損）→ 採用 PatchCore 的結果。
3. 其他情況 → 採用 finetune 的結果（good、異物、水量異常、瓶蓋未蓋）。

各類負責的方法是依 FSCIL 3-shot、3 個種子的召回率比較決定的：
    QR碼異常  finetune 0.07 / PatchCore 0.68
    瓶身破損  finetune 0.07 / PatchCore 0.17
    異物      finetune 0.91 / PatchCore 0.71
    水量異常  finetune 0.38 / PatchCore 0.21
    瓶蓋未蓋  finetune 1.00 / PatchCore 0.83
"""

from __future__ import annotations

import numpy as np

from image_recognition.data import CLASSES

DEFAULT_PATCHCORE_CLASSES = ("QR碼異常", "瓶身破損")


def _normalize(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0, None)
    return p / p.sum(1, keepdims=True).clip(min=1e-12)


def combine(
    finetune_probs: np.ndarray,
    patchcore_probs: np.ndarray | None = None,
    empty_tube: np.ndarray | None = None,
    patchcore_classes=DEFAULT_PATCHCORE_CLASSES,
) -> np.ndarray:
    """回傳結合後的 6 類分數 [N, 6]（每列加總為 1，argmax 就是最終類別）。"""
    out = _normalize(finetune_probs.astype(np.float32))
    if patchcore_probs is not None:
        pc = _normalize(patchcore_probs.astype(np.float32))
        pc_pred = np.array([CLASSES[i] for i in pc.argmax(1)])
        take = np.isin(pc_pred, list(patchcore_classes))
        out[take] = pc[take]
    if empty_tube is not None:
        out[np.asarray(empty_tube, bool)] = np.eye(len(CLASSES), dtype=np.float32)[CLASSES.index("水量異常")]
    return out
