"""畫圖用的小工具：中文字型、熱圖配色、把熱圖疊在原圖上。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

_FONTS = [
    "C:/Windows/Fonts/msjh.ttc",  # Windows 微軟正黑體
    "/System/Library/Fonts/PingFang.ttc",  # macOS
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def font(size: int):
    for f in _FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def jet(x: np.ndarray) -> np.ndarray:
    """0~1 → RGB（藍→綠→黃→紅）。"""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def overlay(img: np.ndarray, heat: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """heat（0~1，和 img 一樣大）越高越紅；0 的地方保持原圖。"""
    alpha = (strength * np.clip(heat, 0, 1))[..., None]
    return (img * (1 - alpha) + jet(heat) * alpha).astype(np.uint8)


def resize_map(m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """把小張的熱圖放大成 size=(寬, 高)。"""
    return np.asarray(Image.fromarray(np.asarray(m, dtype=np.float32)).resize(size, Image.BILINEAR))
