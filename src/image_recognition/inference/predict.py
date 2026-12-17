"""用訓練好的模型把測試圖片分成 6 類。

    python -m image_recognition.inference.predict \
        --checkpoint outputs/model.pt --input data/test --out outputs/predictions.csv \
        --sort-into outputs/sorted

``--sort-into`` 會依預測結果把圖片複製到 good/、異物/ 等 6 個資料夾。
``--checkpoint`` 可以給多個模型，機率平均後再分類（例如 3 個種子的模型一起投票）。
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="6 類缺陷分類：推論")
    ap.add_argument(
        "--checkpoint",
        nargs="+",
        default=["outputs/model.pt"],
        help="可以給多個模型（例如 3 個種子各訓練一個），會把機率平均後再決定類別",
    )
    ap.add_argument("--input", required=True, help="測試圖片資料夾（會往下找子資料夾）")
    ap.add_argument("--out", default="outputs/predictions.csv")
    ap.add_argument("--sort-into", help="依預測結果把圖片複製到這個資料夾底下的 6 個子資料夾")
    args = ap.parse_args(argv)

    paths = sorted(p for p in Path(args.input).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"{args.input} 裡找不到圖片")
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
