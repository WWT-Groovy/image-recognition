"""在整份 train 上做「依管子分組」的交叉驗證，比較：finetune、finetune＋合成瓶身破損、
以及和 PatchCore、空管規則的各種結合方式。用來決定最終模型要怎麼組，不會用到 TEST。

    python scripts/cv_combined.py --data-dir data/train --folds 3 --synthetic-broken 100 --out outputs/cv_combined

每一折的預測都會存檔，中斷後重跑會從上次的地方接著做。
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from image_recognition.data import CLASSES, group_kfold, merge_similar_groups, scan_dataset, summarize
from image_recognition.ensemble import combine
from image_recognition.evaluation import compute_metrics
from image_recognition.rules import is_empty_tube
from image_recognition.training.fewshot_eval import SUMMARY_KEYS, _fmt
from image_recognition.training.train import fit_and_predict, load_config, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--config", default="configs/fscil.yaml")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--synthetic-broken", type=int, default=100)
    ap.add_argument("--out", default="outputs/cv_combined")
    ap.add_argument("--runs", default="patchcore,ft,ft_synth", help="要跑哪些（逗號分隔）：patchcore、ft、ft_synth")
    args = ap.parse_args()

    cfg = load_config(args.config)
    samples = merge_similar_groups(scan_dataset(args.data_dir))
    print(summarize(samples))
    folds = group_kfold(samples, args.folds, cfg["training"]["seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {
        "patchcore": {"method": "patchcore"},
        "ft": {"method": "finetune", "synthetic_broken": 0},
        "ft_synth": {"method": "finetune", "synthetic_broken": args.synthetic_broken},
    }
    runs = {k: v for k, v in runs.items() if k in args.runs.split(",")}
    probs = {k: np.zeros((len(samples), len(CLASSES)), dtype=np.float32) for k in runs}
    for k, (tr, va) in enumerate(folds):
        train = [samples[i] for i in tr]
        val = [samples[i] for i in va]
        for name, opt in runs.items():
            f = out / f"fold{k}_{name}.npy"
            if f.exists():
                probs[name][va] = np.load(f)
                continue
            print(f"[fold {k + 1}/{len(folds)}] {name}: train {len(train)}  val {len(val)}", flush=True)
            c = copy.deepcopy(cfg)
            c["method"] = opt["method"]
            c["training"]["synthetic_broken"] = opt.get("synthetic_broken", 0)
            set_seed(c["training"]["seed"] + k)
            _, p = fit_and_predict(c, train, val)
            np.save(f, p)
            probs[name][va] = p

    empty = np.array([is_empty_tube(s.path) for s in samples])
    variants = {}
    if "ft" in probs:
        variants["finetune"] = probs["ft"]
    if "ft_synth" in probs:
        variants["finetune＋合成"] = probs["ft_synth"]
        variants["finetune＋合成＋空管規則"] = combine(probs["ft_synth"], None, empty)
    if "patchcore" in probs and "ft" in probs:
        variants["結合(QR+破損給PC)"] = combine(probs["ft"], probs["patchcore"], empty, ("QR碼異常", "瓶身破損"))
        variants["結合(QR給PC)"] = combine(probs["ft"], probs["patchcore"], empty, ("QR碼異常",))
    if "patchcore" in probs and "ft_synth" in probs:
        variants["合成＋結合(QR給PC)"] = combine(probs["ft_synth"], probs["patchcore"], empty, ("QR碼異常",))
        variants["合成＋結合(QR+破損給PC)"] = combine(probs["ft_synth"], probs["patchcore"], empty, ("QR碼異常", "瓶身破損"))
    rows = {}
    for name, p in variants.items():
        rows[name] = [compute_metrics([samples[i] for i in va], p[va]) for _, va in folds]
    lines = [f"整份 train、依管子分組 {len(folds)} 折交叉驗證（平均 ± 標準差）", ""]
    for name, r in rows.items():
        lines.append(f"[{name}]")
        lines += [f"  {k:<16} {_fmt([x[k] for x in r])}" for k in SUMMARY_KEYS]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
