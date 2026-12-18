"""用訓練好的模型把測試圖片分成 6 類。

    python -m image_recognition.inference.predict \
        --checkpoint outputs/model.pt --input data/test --out outputs/predictions.csv \
        --sort-into outputs/sorted

``--sort-into`` 會依預測結果把圖片複製到 good/、異物/ 等 6 個資料夾。
``--checkpoint`` 可以給多個模型，機率平均後再分類（例如 3 個種子的模型一起投票）。

結合模式（每類用最適合的方法，見 image_recognition.ensemble）：

    python -m image_recognition.inference.predict --input data/test --sort-into outputs/sorted \
        --finetune outputs/fscil/resnet18_finetune/3shot_seed*/model.pt \
        --patchcore outputs/fscil/wide_resnet50_2_patchcore/3shot_seed*/model.pt \
        --empty-tube-rule
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch

from image_recognition.data import CLASSES, IMAGE_EXTS, Sample
from image_recognition.model import build_model
from image_recognition.training.train import (
    extract_features,
    predict_finetune,
    predict_linear_probe,
    predict_prototype,
)


def predict(checkpoint: str | Path, paths: list[Path]) -> np.ndarray:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    samples = [Sample(path=p) for p in paths]
    if ckpt["method"] == "linear_probe":
        return predict_linear_probe(ckpt["classifier"], extract_features(cfg, samples))
    if ckpt["method"] == "patchcore":
        from image_recognition.anomaly.patchcore import PatchCore

        return PatchCore.from_state(ckpt["patchcore"]).predict(samples)[0]
    if ckpt["method"] == "prototype":
        return predict_prototype(ckpt["prototypes"], extract_features(cfg, samples))
    model = build_model(cfg["model"]["backbone"], len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return predict_finetune(model, cfg, samples)


def _expand(paths: list[str] | None) -> list[str] | None:
    """Windows 的終端機不會展開 *，這裡自己展開。"""
    if not paths:
        return paths
    import glob

    out = []
    for p in paths:
        out += sorted(glob.glob(p)) if any(ch in p for ch in "*?[") else [p]
    if not out:
        raise SystemExit(f"找不到模型檔：{paths}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="6 類缺陷分類：推論")
    ap.add_argument(
        "--checkpoint",
        nargs="+",
        default=["outputs/model.pt"],
        help="可以給多個模型（例如 3 個種子各訓練一個），會把機率平均後再決定類別",
    )
    ap.add_argument("--input", required=True, help="測試圖片資料夾（會往下找子資料夾）")
    ap.add_argument("--finetune", nargs="+", help="結合模式：finetune 模型（可多個，機率平均）")
    ap.add_argument("--patchcore", nargs="+", help="結合模式：PatchCore 模型（可多個，分數平均）")
    ap.add_argument(
        "--patchcore-classes",
        nargs="+",
        default=["QR碼異常", "瓶身破損"],
        help="結合模式：PatchCore 判成這些類別時採用 PatchCore 的結果（例如只給 瓶身破損）",
    )
    ap.add_argument("--empty-tube-rule", action="store_true", help="結合模式：加上空管規則")
    ap.add_argument("--out", default="outputs/predictions.csv")
    ap.add_argument("--sort-into", help="依預測結果把圖片複製到這個資料夾底下的 6 個子資料夾")
    args = ap.parse_args(argv)
    args.checkpoint, args.finetune, args.patchcore = map(_expand, (args.checkpoint, args.finetune, args.patchcore))

    paths = sorted(p for p in Path(args.input).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"{args.input} 裡找不到圖片")
    if args.finetune or args.patchcore:
        from image_recognition.ensemble import combine
        from image_recognition.rules import is_empty_tube

        if not args.finetune:
            raise SystemExit("結合模式需要 --finetune 模型")
        ft = np.mean([predict(c, paths) for c in args.finetune], axis=0)
        pc = np.mean([predict(c, paths) for c in args.patchcore], axis=0) if args.patchcore else None
        empty = np.array([is_empty_tube(p) for p in paths]) if args.empty_tube_rule else None
        probs = combine(ft, pc, empty, tuple(args.patchcore_classes))
    else:
        probs = np.mean([predict(c, paths) for c in args.checkpoint], axis=0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "prediction", *[f"p_{c}" for c in CLASSES]])
        for p, row in zip(paths, probs):
            w.writerow([str(p), CLASSES[int(row.argmax())], *[f"{v:.4f}" for v in row]])
    print(f"預測結果已存到 {out}")

    if args.sort_into:
        for p, row in zip(paths, probs):
            dst = Path(args.sort_into) / CLASSES[int(row.argmax())]
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / p.name)
        print(f"圖片已依預測分到 {args.sort_into}")


if __name__ == "__main__":
    main()
