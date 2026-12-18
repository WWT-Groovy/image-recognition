"""規則式檢查（不需要訓練）。

空管檢查（水量異常的一種）：有液體的管子，液面會在管內形成一條橫跨管寬的水平線；
完全沒有液體的管子找不到這條線。

做法：在管子範圍內，逐列計算「有多少比例的寬度出現明顯的上下亮度變化」，
取最大值當作「液面線強度」。強度低於門檻 → 判定為空管。

注意：座標範圍是依這組 MVTec AD 2 影像（1400x1900，管子在畫面中間、上方有一條架子橫桿）設定的，
換了拍攝條件要重新確認。在訓練集上，良品與其他缺陷的強度都 >= 0.5，空管約 0.07~0.31。
只能抓「完全空管」，液面偏低但仍有液體的情況抓不到。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

EMPTY_TUBE_THRESHOLD = 0.4


def liquid_line_strength(path: str | Path) -> float:
    im = Image.open(path).convert("L").reduce(2)  # 700 x 950
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    h = a.shape[0]
    gy = np.abs(a[2:] - a[:-2])
    rows = np.zeros(h)
    # 原圖 y = 420 ~ 1640：避開上方橫桿和最下面的管尖
    for y in range(210, min(820, h - 3)):
        r = a[y + 1]
        walls = np.where(r < 120)[0]
        walls = walls[(walls > 100) & (walls < 600)]  # 管壁是暗線
        if len(walls) < 2:
            continue
        xl, xr = walls.min(), walls.max()
        if xr - xl < 60:
            continue
        m = int((xr - xl) * 0.12)
        rows[y] = (gy[y, xl + m : xr - m] > 12).mean()
    rows = np.convolve(rows, np.ones(3) / 3, "same")
    return float(rows.max())


def is_empty_tube(path: str | Path, threshold: float = EMPTY_TUBE_THRESHOLD) -> bool:
    return liquid_line_strength(path) < threshold
