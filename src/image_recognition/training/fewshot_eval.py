"""少樣本實驗：用 support 訓練、在 query 評估，跑完所有種子後算平均 ± 標準差。

資料夾由 scripts/make_fewshot_split.py 產生（或直接解壓 3shot_seed0.zip 等檔案）：

    data/fewshot/
    ├── 3shot_seed0/  support/  query/  manifest.csv
    ├── 3shot_seed1/
    └── 3shot_seed2/

用法：

    # ResNet18 和 ResNet50，各跑 3 種方法、3 個種子
    python -m image_recognition.training.fewshot_eval --root data/fewshot --k 3 \\
        --backbones resnet18 resnet50 --methods prototype linear_probe finetune

結果：
    outputs/fewshot/summary.txt                    每個 (骨幹, 方法) 3 個種子的平均 ± 標準差
    outputs/fewshot/runs.csv                       每一次實驗的數字
    outputs/fewshot/<骨幹>_<方法>/3shot_seedN/      報告（report.txt）與模型（model.pt）
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch

from image_recognition.data import CLASSES
from image_recognition.evaluation import compute_metrics, report
from image_recognition.fewshot import load_episode
from image_recognition.model import build_feature_extractor
from image_recognition.training.train import extract_features, fit_and_predict, load_config, set_seed

FEATURE_METHODS = {"prototype", "linear_probe"}
SUMMARY_KEYS = ["accuracy", "macro_f1", "miss_rate", "false_alarm", "auroc"] + [f"recall_{c}" for c in CLASSES]


def _fmt(values: list[float]) -> str:
    v = np.array(values, dtype=float)
    return f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="少樣本實驗：support 訓練、query 評估、跨種子平均")
    ap.add_argument("--root", default="data/fewshot", help="放 3shot_seed0/ 等資料夾的地方")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--config", default="configs/fewshot.yaml")
    ap.add_argument("--backbones", nargs="+", default=["resnet18"])
    ap.add_argument("--methods", nargs="+", default=["prototype", "linear_probe", "finetune"],
                    choices=["prototype", "linear_probe", "finetune", "patchcore"])
    ap.add_argument("--out", default="outputs/fewshot")
    ap.add_argument("--no-save-models", action="store_true", help="不存 model.pt（省空間）")
    ap.add_argument("--sampler", choices=["random", "balanced"], help="finetune 的取樣方式，預設看設定檔")
    args = ap.parse_args(argv)

    base_cfg = load_config(args.config)
    if args.sampler:
        base_cfg["training"]["sampler"] = args.sampler
    episodes = sorted(Path(args.root).glob(f"{args.k}shot_seed*"))
    if not episodes:
        raise SystemExit(f"{args.root} 底下找不到 {args.k}shot_seed* 資料夾")
    out = Path(args.out)
    rows: list[dict] = []

    pc_backbone = base_cfg.get("patchcore", {}).get("backbone", "wide_resnet50_2")
    for bi, backbone in enumerate(args.backbones):
        cfg_b = copy.deepcopy(base_cfg)
        cfg_b["model"]["backbone"] = backbone
        extractor = None
        if FEATURE_METHODS & set(args.methods):
            extractor = build_feature_extractor(backbone, cfg_b["model"]["pretrained"])
        for ep_dir in episodes:
            ep = load_episode(ep_dir)
            print(f"\n=== {backbone} / {ep_dir.name}: support {len(ep.support)} 張, query {len(ep.query)} 張")
            feats_s = feats_q = None
            if extractor is not None:
                feats_s = extract_features(cfg_b, ep.support, extractor)
                feats_q = extract_features(cfg_b, ep.query, extractor)
            for method in args.methods:
                if method == "patchcore" and bi > 0:
                    continue  # PatchCore 用自己設定檔裡的骨幹，不必每個 backbone 重跑
                cfg = copy.deepcopy(cfg_b)
                cfg["method"] = method
                set_seed(cfg["training"]["seed"] + max(ep.seed, 0))
                use_feats = method in FEATURE_METHODS
                state, probs = fit_and_predict(
                    cfg, ep.support, ep.query, feats_s if use_feats else None, feats_q if use_feats else None
                )
                m = compute_metrics(ep.query, probs)
                print(f"  {method:<13} 準確率 {m['accuracy']:.3f}  Macro-F1 {m['macro_f1']:.3f}")
                name = f"{pc_backbone}_patchcore" if method == "patchcore" else f"{backbone}_{method}"
                run_dir = out / name / ep_dir.name
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "report.txt").write_text(report(ep.query, probs), encoding="utf-8")
                # 存下每張 query 的預測，之後可以用 scripts/combine_methods.py 結合不同方法
                np.save(run_dir / "query_probs.npy", probs)
                (run_dir / "query_files.txt").write_text(
                    "\n".join(f"{s.primary_label}/{s.path.name}" for s in ep.query), encoding="utf-8"
                )
                if not args.no_save_models:
                    torch.save({"config": cfg, "classes": CLASSES, "method": method, **state}, run_dir / "model.pt")
                rows.append({"backbone": pc_backbone if method == "patchcore" else backbone,
                             "method": method, "episode": ep_dir.name, **m})

    with (out / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["backbone", "method", "episode", *SUMMARY_KEYS])
        w.writeheader()
        w.writerows(rows)

    lines = [f"{args.k}-shot，{len(episodes)} 個種子的平均 ± 標準差（在 query 上評估）"]
    for backbone, method in dict.fromkeys((r["backbone"], r["method"]) for r in rows):
        sel = [r for r in rows if r["backbone"] == backbone and r["method"] == method]
        if sel:
            lines.append(f"\n[{backbone} / {method}]")
            lines += [f"  {k:<16} {_fmt([r[k] for r in sel])}" for k in SUMMARY_KEYS]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n已存到 {out / 'summary.txt'} 與 {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
