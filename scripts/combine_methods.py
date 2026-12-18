"""評估「每一類用最適合的方法」的結合效果（需要先用 fewshot_eval 跑過 finetune 和 patchcore）。

    python scripts/combine_methods.py --root data/fscil --runs outputs/fscil \
        --finetune-run resnet18_finetune --patchcore-run wide_resnet50_2_patchcore --empty-tube-rule

會比較：finetune 單獨、PatchCore 單獨、結合（＋空管規則），輸出 3 個種子的平均 ± 標準差。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from image_recognition.ensemble import DEFAULT_PATCHCORE_CLASSES, combine
from image_recognition.evaluation import compute_metrics, report
from image_recognition.fewshot import load_episode
from image_recognition.rules import is_empty_tube
from image_recognition.training.fewshot_eval import SUMMARY_KEYS, _fmt


def _load(run_dir: Path, ep) -> np.ndarray:
    files = (run_dir / "query_files.txt").read_text(encoding="utf-8").splitlines()
    expected = [f"{s.primary_label}/{s.path.name}" for s in ep.query]
    if files != expected:
        raise SystemExit(f"{run_dir} 的 query 順序和資料夾不一致，請重新跑 fewshot_eval")
    return np.load(run_dir / "query_probs.npy")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/fscil")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--runs", default="outputs/fscil")
    ap.add_argument("--finetune-run", default="resnet18_finetune")
    ap.add_argument("--patchcore-run", default="wide_resnet50_2_patchcore")
    ap.add_argument("--patchcore-classes", nargs="+", default=list(DEFAULT_PATCHCORE_CLASSES))
    ap.add_argument("--empty-tube-rule", action="store_true", help="加上空管規則（判成水量異常）")
    args = ap.parse_args()

    runs = Path(args.runs)
    rows: dict[str, list[dict]] = {}
    for ep_dir in sorted(Path(args.root).glob(f"{args.k}shot_seed*")):
        ep = load_episode(ep_dir)
        ft = _load(runs / args.finetune_run / ep_dir.name, ep)
        pc = _load(runs / args.patchcore_run / ep_dir.name, ep)
        variants = {
            "finetune": ft,
            "patchcore": pc,
            "結合": combine(ft, pc, patchcore_classes=args.patchcore_classes),
        }
        if args.empty_tube_rule:
            empty = np.array([is_empty_tube(s.path) for s in ep.query])
            variants["結合＋空管規則"] = combine(ft, pc, empty, args.patchcore_classes)
        for name, probs in variants.items():
            rows.setdefault(name, []).append(compute_metrics(ep.query, probs))
        best = list(variants)[-1]
        out = runs / "combined" / ep_dir.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.txt").write_text(report(ep.query, variants[best]), encoding="utf-8")
        print(f"{ep_dir.name}: " + "  ".join(f"{n} {compute_metrics(ep.query, p)['accuracy']:.3f}" for n, p in variants.items()))

    lines = [f"{args.k}-shot，每類用最適合的方法（PatchCore 負責：{'、'.join(args.patchcore_classes)}）", ""]
    names = list(rows)
    lines.append(f"{'':<18}" + "".join(f"{n:>16}" for n in names))
    for k in SUMMARY_KEYS:
        lines.append(f"{k:<18}" + "".join(f"{_fmt([r[k] for r in rows[n]]):>16}" for n in names))
    text = "\n".join(lines)
    (runs / "combined" / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n已存到 {runs / 'combined' / 'summary.txt'}")


if __name__ == "__main__":
    main()
