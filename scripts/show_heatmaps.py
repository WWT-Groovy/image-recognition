"""把 PatchCore 的異常熱圖疊在原圖上，存成一張總覽圖。

    python scripts/show_heatmaps.py --checkpoint outputs/fscil/wide_resnet50_2_patchcore/3shot_seed0/model.pt \
        --input data/fscil/3shot_seed0/query --out outputs/heatmaps.png --per-class 4

每張小圖上方會寫：真實類別（資料夾名稱）→ 預測類別、異常分數。分數超過門檻才會被判成不良。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from image_recognition.anomaly.patchcore import PatchCore
from image_recognition.data import CLASSES, scan_dataset

_FONTS = [
    "C:/Windows/Fonts/msjh.ttc",  # Windows 微軟正黑體
    "/System/Library/Fonts/PingFang.ttc",  # macOS
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _font(size: int):
    for f in _FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _jet(x: np.ndarray) -> np.ndarray:
    """0~1 → RGB（藍→綠→黃→紅）。"""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="資料夾（good/、bad/<類別>/ 結構）")
    ap.add_argument("--out", default="outputs/heatmaps.png")
    ap.add_argument("--per-class", type=int, default=4, help="每類最多畫幾張")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["patchcore"]
    pc = PatchCore.from_state(state)

    rng = random.Random(args.seed)
    samples = scan_dataset(args.input)
    picked = []
    for c in CLASSES:
        cs = [s for s in samples if s.primary_label == c]
        picked += rng.sample(cs, min(args.per_class, len(cs)))
    probs, maps, scores = pc.predict(picked)

    # 熱圖顏色範圍：低於門檻 80% 的地方不上色，越紅越異常
    lo, hi = state.threshold * 0.8, state.threshold * 1.3
    h, w = state.params["image_size"]
    tw, th = w, h + 40
    cols = args.per_class
    rows = (len(picked) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, th * rows), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(18)
    for i, (s, p, m, sc) in enumerate(zip(picked, probs, maps, scores)):
        img = Image.open(s.path).convert("RGB")
        if state.params["crop"]:
            img = img.crop(tuple(state.params["crop"]))
        img = np.asarray(img.resize((w, h)))
        heat = np.asarray(Image.fromarray(np.clip((m - lo) / (hi - lo), 0, 1).astype(np.float32)).resize((w, h)))
        alpha = (0.55 * np.clip(heat, 0, 1))[..., None]
        over = (img * (1 - alpha) + _jet(heat) * alpha).astype(np.uint8)
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(Image.fromarray(over), (x, y + 40))
        pred = CLASSES[int(p.argmax())]
        ok = pred in s.labels
        draw.text((x + 4, y + 2), f"{s.primary_label} → {pred}", fill="black" if ok else "red", font=font)
        draw.text((x + 4, y + 21), f"分數 {sc:.1f}（門檻 {state.threshold:.1f}）", fill="gray", font=font)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"已存到 {args.out}（紅字 = 預測錯誤）")


if __name__ == "__main__":
    main()
