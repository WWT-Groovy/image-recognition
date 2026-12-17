"""合成「瓶身破損」：在良品照片的管壁上畫出仿真的裂痕，或把管尖做成斷掉的樣子。

真實的瓶身破損只有十幾張，模型學不到「裂痕長什麼樣子」。這裡用良品照片合成，
每個 epoch 都重新隨機產生（位置、長度、彎曲、粗細、深淺都不同），讓模型看到大量不同的裂痕。

座標是依這組 MVTec AD 2 影像（1400x1900，管子在畫面中間）設定的。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _tube_span(a: np.ndarray, y: int) -> tuple[int, int] | None:
    """第 y 列管壁的左右位置（管壁是暗線）。"""
    row = a[y]
    dark = np.where(row < 120)[0]
    dark = dark[(dark > 250) & (dark < 1150)]
    if len(dark) < 2 or dark.max() - dark.min() < 120:
        return None
    return int(dark.min()), int(dark.max())


def _bezier(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t**2 * np.array(p2)


def add_crack(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """在管子內畫 1～2 條細長、微彎的暗色裂痕。"""
    g = img.convert("L")
    a = np.asarray(g, dtype=np.float32)
    h, w = a.shape
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    n_cracks = 1 if rng.random() < 0.75 else 2
    drawn = 0
    for _ in range(20):
        if drawn >= n_cracks:
            break
        y0 = int(rng.uniform(450, 1550))
        span = _tube_span(a, y0)
        if span is None:
            continue
        xl, xr = span
        m = (xr - xl) * 0.08
        x0 = rng.uniform(xl + m, xr - m)
        length = rng.uniform(200, 600)
        ang = np.deg2rad(rng.normal(0, 30)) + (np.pi if rng.random() < 0.5 else 0)  # 大致沿著管子方向
        x2, y2 = x0 + length * np.sin(ang), y0 + length * np.cos(ang)
        bend = rng.normal(0, length * 0.12)
        x1, y1 = (x0 + x2) / 2 + bend * np.cos(ang), (y0 + y2) / 2 - bend * np.sin(ang)
        pts = _bezier((x0, y0), (x1, y1), (x2, y2))
        # 只保留在管子裡面的部分
        keep = []
        for x, y in pts:
            yy = int(np.clip(y, 0, h - 1))
            sp = _tube_span(a, yy)
            keep.append(sp is not None and sp[0] + 4 < x < sp[1] - 4)
        pts = pts[np.array(keep)]
        if len(pts) < 15:
            continue
        width = int(rng.integers(2, 4))
        draw.line([tuple(p) for p in pts], fill=255, width=width, joint="curve")
        drawn += 1
    if not drawn:
        return img
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.2))), dtype=np.float32) / 255
    dark = rng.uniform(70, 140)
    out = a - dark * m
    if rng.random() < 0.5:  # 裂痕旁邊的反光
        out += np.roll(m, int(rng.choice([-3, 3])), axis=1) * rng.uniform(10, 30)
    out = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return out.convert(img.mode)


def break_tip(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """把管尖切掉一段：切口以下的管子換成背景，切口畫一條不規則的暗邊。"""
    g = img.convert("L")
    a = np.asarray(g, dtype=np.float32).copy()
    h, w = a.shape
    rows = [y for y in range(1300, h - 20, 4) if _tube_span(a, y) is not None]
    if len(rows) < 5:
        return img
    tip = max(rows)
    y_cut = int(tip - rng.uniform(30, 120))
    bg = float(np.median(a[50:300, 50:200]))
    span = _tube_span(a, y_cut) or (600, 800)
    xl, xr = span[0] - 15, span[1] + 15
    edge = y_cut + np.cumsum(rng.normal(0, 1.5, xr - xl)).astype(int)
    for i, x in enumerate(range(xl, xr)):
        y = int(np.clip(edge[i], 0, h - 1))
        a[y:, x] = bg + rng.normal(0, 2, h - y)
        a[max(0, y - 2) : y + 1, x] = rng.uniform(40, 90)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert(img.mode)


def make_broken(img: Image.Image, rng: np.random.Generator, tip_prob: float = 0.25) -> Image.Image:
    """隨機產生一張「瓶身破損」：多數是裂痕，少數是斷掉的管尖。"""
    if rng.random() < tip_prob:
        return break_tip(img, rng)
    return add_crack(img, rng)
