"""畫出最終做法的熱圖，每類一張：

- 左：PatchCore 異常熱圖（和良品不一樣的地方，越紅越異常；只看管子附近）
- 右：finetune 模型的 Grad-CAM（分類模型做判斷時看哪裡；多個模型取平均）

    # 先用 predict 產生預測 CSV
    python -m image_recognition.inference.predict --input data/test --out outputs/predictions.csv \\
        --finetune outputs/final_full/model.pt outputs/final/model.pt --empty-tube-rule \\
        --patchcore outputs/patchcore/model.pt --patchcore-classes 瓶身破損
    # 每類挑 4 張畫熱圖 → outputs/heatmaps/<類別>.png 與 overview.png
    python scripts/show_final_heatmaps.py --predictions outputs/predictions.csv \\
        --finetune outputs/final_full/model.pt outputs/final/model.pt \\
        --patchcore outputs/patchcore/model.pt --out outputs/heatmaps

--labels 給一個「檔名,標註」的 CSV：優先挑標註和預測一致的圖，並在圖上寫出標註（不一致用紅字）。
--label-class 瓶身破損：改畫「標註是瓶身破損」的全部圖片，並放大管子（原圖｜PatchCore｜Grad-CAM）。
--each：畫到的每張圖另外各存一張；--all：CSV 裡每張圖都畫（552 張在 CPU 上約 30 分鐘）。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from image_recognition.anomaly.patchcore import PatchCore
from image_recognition.data import CLASSES, Sample, load_image, merge_similar_groups
from image_recognition.model import build_model
from image_recognition.transforms import eval_transform
from image_recognition.viz import font, overlay, resize_map

FULL = (280, 380)  # 整張圖的小圖大小（寬, 高）
EACH = (466, 632)  # 每張圖各存一張時，每格的大小
TUBE = (300, 633)  # 放大管子時的小圖大小
TUBE_BOX = (250, 0, 1150, 1900)  # 管子附近（原圖座標）


class GradCam:
    """finetune 模型最後一個卷積層（layer4）的 Grad-CAM。"""

    def __init__(self, checkpoint: str):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.model = build_model(cfg["model"]["backbone"], len(CLASSES), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.crop = tuple(cfg["data"]["crop"]) if cfg["data"].get("crop") else None
        self.tf = eval_transform(cfg["data"]["image_size"], self.crop)

    def __call__(self, img: Image.Image, cls: int):
        """回傳 (0~1 的熱圖, 它在原圖上的範圍 (左, 上, 右, 下))。"""
        acts = {}
        hook = self.model.layer4.register_forward_hook(lambda m, i, o: acts.update(a=o))
        logits = self.model(self.tf(img)[None])
        hook.remove()
        (g,) = torch.autograd.grad(logits[0, cls], acts["a"])
        cam = torch.relu((g.mean((2, 3), keepdim=True) * acts["a"]).sum(1))[0].detach().numpy()
        return cam / (cam.max() + 1e-8), self.crop or (0, 0, *img.size)


def combined_cam(raws, view: tuple[int, int, int, int], size: tuple[int, int]):
    """把每個模型的 Grad-CAM（[(熱圖, 範圍)...]）貼回原圖座標（畫面範圍 view），重疊的地方取平均。"""
    w, h = size
    sx, sy = w / (view[2] - view[0]), h / (view[3] - view[1])
    acc, cnt = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for cam, box in raws:
        x0, y0 = round((box[0] - view[0]) * sx), round((box[1] - view[1]) * sy)
        x1, y1 = round((box[2] - view[0]) * sx), round((box[3] - view[1]) * sy)
        m = resize_map(cam, (x1 - x0, y1 - y0))
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        acc[cy0:cy1, cx0:cx1] += m[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        cnt[cy0:cy1, cx0:cx1] += 1
    cam = acc / np.maximum(cnt, 1)
    return np.clip((cam - 0.2) / 0.8, 0, 1)  # 只上色比較明顯的區域


def patchcore_heat(m: np.ndarray, threshold: float, crop, view, size):
    """PatchCore 的異常圖（只涵蓋 crop 範圍）轉成畫面範圍 view 上的 0~1 熱圖。"""
    w, h = size
    sx, sy = w / (view[2] - view[0]), h / (view[3] - view[1])
    crop = crop or view
    x0, y0 = round((crop[0] - view[0]) * sx), round((crop[1] - view[1]) * sy)
    x1, y1 = round((crop[2] - view[0]) * sx), round((crop[3] - view[1]) * sy)
    lo, hi = threshold * 0.8, threshold * 1.3  # 低於門檻 80% 的地方不上色
    out = np.zeros((h, w), np.float32)
    heat = resize_map(np.clip((m - lo) / (hi - lo), 0, 1), (x1 - x0, y1 - y0))
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    out[cy0:cy1, cx0:cx1] = heat[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    return out


def one_per_tube(rows, n: int):
    """同一支管子常有兩張照片（不同光線），只留第一張，畫出來的例子才不會重複。"""
    samples = merge_similar_groups([Sample(path=r["path"], group=i) for i, r in enumerate(rows)])
    seen, out = set(), []
    for r, s in zip(rows, samples):
        if s.group not in seen:
            seen.add(s.group)
            out.append(r)
    return out[:n]


def read_predictions(path: str):
    with open(path, encoding="utf-8-sig") as f:
        return [
            {"path": Path(r["path"]), "pred": r["prediction"], "p": float(r[f"p_{r['prediction']}"])}
            for r in csv.DictReader(f)
        ]


def read_labels(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return {Path(r[0]).name: r[1] for r in rows[1:] if len(r) >= 2 and r[1]}


def draw_sheet(items, panels, size, per_row: int, header_h=58):
    """items：[(標題第一行, 標題第二行, 是否標紅, [小圖...])]，每列 per_row 個。"""
    w, h = size
    cap_h, gap = 24, 16
    iw, ih = len(panels) * w, header_h + cap_h + h
    cols = min(per_row, len(items))
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (iw + gap) - gap, rows * (ih + gap) - gap), "white")
    d = ImageDraw.Draw(sheet)
    f18, f15 = font(18), font(15)
    for k, (line1, line2, wrong, tiles) in enumerate(items):
        x, y = (k % cols) * (iw + gap), (k // cols) * (ih + gap)
        d.text((x + 4, y + 4), line1, fill="red" if wrong else "black", font=f18)
        d.text((x + 4, y + 30), line2, fill="gray", font=f15)
        for j, (name, tile) in enumerate(zip(panels, tiles)):
            d.text((x + j * w + 4, y + header_h + 2), name, fill="dimgray", font=f15)
            sheet.paste(Image.fromarray(tile), (x + j * w, y + header_h + cap_h))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="inference.predict 產生的 CSV")
    ap.add_argument("--finetune", nargs="+", required=True, help="finetune 模型（多個時 Grad-CAM 取平均）")
    ap.add_argument("--patchcore", required=True, help="PatchCore 模型")
    ap.add_argument("--labels", help="「檔名,標註」CSV（有標頭），例如人工標註的正式 TEST")
    ap.add_argument("--label-class", help="只畫標註是這一類的全部圖片，並放大管子")
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--each", action="store_true", help="畫到的每張圖另外各存一張（原圖｜PatchCore｜Grad-CAM），放在 <out>/<預測類別>/")
    ap.add_argument("--all", action="store_true", help="預測 CSV 裡的每張圖都畫，各存一張（不畫總覽）")
    ap.add_argument("--out", default="outputs/heatmaps")
    args = ap.parse_args()

    preds = read_predictions(args.predictions)
    labels = read_labels(args.labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.all:
        groups = {c: [r for r in preds if r["pred"] == c] for c in CLASSES}
        args.each = True
    elif args.label_class:
        groups = {args.label_class: [r for r in preds if labels.get(r["path"].name) == args.label_class]}
    else:
        groups = {}
        for c in CLASSES:
            cand = [r for r in preds if r["pred"] == c]
            # 先挑標註和預測一致的，再挑沒有標註的，信心高的優先
            cand.sort(key=lambda r: (0 if labels.get(r["path"].name) == c else 2 if r["path"].name in labels else 1, -r["p"]))
            groups[c] = one_per_tube(cand[: args.per_class * 3], args.per_class)

    picked = [r for g in groups.values() for r in g]
    if not picked:
        raise SystemExit("沒有可畫的圖片")
    state = torch.load(args.patchcore, map_location="cpu", weights_only=False)["patchcore"]
    pc = PatchCore.from_state(state)
    info = {}
    for i in range(0, len(picked), 16):  # 分批算，圖片多時記憶體才夠
        chunk = picked[i : i + 16]
        _, maps, scores = pc.predict([Sample(path=r["path"]) for r in chunk])
        info.update({r["path"]: (m, s) for r, m, s in zip(chunk, maps, scores)})
    cams = [GradCam(c) for c in args.finetune]
    crop = tuple(state.params["crop"]) if state.params.get("crop") else None

    tube = bool(args.label_class)
    size = TUBE if tube else FULL
    panels = ["原圖", "PatchCore 異常", "模型關注 Grad-CAM"] if tube else ["PatchCore 異常", "模型關注 Grad-CAM"]
    def tiles_at(img, m, raws, view, sz, with_base):
        base = np.asarray(img.crop(view).resize(sz))
        heat = patchcore_heat(m, state.threshold, crop, view, sz)
        tiles = [overlay(base, heat), overlay(base, combined_cam(raws, view, sz), 0.5)]
        return [base, *tiles] if with_base else tiles

    sheets, done = [], 0
    for c, rows in groups.items():
        items = []
        for r in rows:
            img = load_image(r["path"])
            m, score = info[r["path"]]
            cls = CLASSES.index(r["pred"])
            raws = [gc(img, cls) for gc in cams]
            lab = labels.get(r["path"].name)
            line1 = f"預測 {r['pred']}" + (f"（標註 {lab}）" if lab else "")
            line2 = f"{r['path'].name}　異常分數 {score:.1f}（門檻 {state.threshold:.1f}）"
            wrong = bool(lab) and lab != r["pred"]
            if args.each:
                one = (line1, line2, wrong, tiles_at(img, m, raws, (0, 0, *img.size), EACH, True))
                d = out / r["pred"]
                d.mkdir(exist_ok=True)
                draw_sheet([one], ["原圖", "PatchCore 異常", "模型關注 Grad-CAM"], EACH, per_row=1).save(d / r["path"].name)
            done += 1
            if args.all:
                if done % 25 == 0:
                    print(f"  {done}/{len(picked)}", flush=True)
                continue
            view = TUBE_BOX if tube else (0, 0, *img.size)
            items.append((line1, line2, wrong, tiles_at(img, m, raws, view, size, tube)))
        if not items:
            continue
        sheet = draw_sheet(items, panels, size, per_row=2 if tube else len(items))
        sheet.save(out / f"{c}.png")
        sheets.append((c, sheet))
        print(f"{c}：{len(items)} 張 → {out / f'{c}.png'}")

    if args.all:
        print(f"全部 {done} 張 → {out}/<預測類別>/")
    if not tube and sheets:
        f24 = font(24)
        width = max(s.width for _, s in sheets)
        total = sum(s.height + 44 for _, s in sheets)
        ov = Image.new("RGB", (width, total), "white")
        d = ImageDraw.Draw(ov)
        y = 0
        for c, s in sheets:
            d.text((4, y + 8), f"最終預測：{c}", fill="black", font=f24)
            ov.paste(s, (0, y + 44))
            y += s.height + 44
        ov.save(out / "overview.png")
        print(f"總覽 → {out / 'overview.png'}")


if __name__ == "__main__":
    main()
