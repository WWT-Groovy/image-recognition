"""產生 N-way K-shot 少樣本資料集。

    python scripts/make_fewshot_split.py --data-dir data/train --out data/fewshot \
        --k 1 3 5 --seeds 0 1 2 2 --copy-query

FSCIL 式（good、異物用全部的圖，其他類別 K-shot）：

    python scripts/make_fewshot_split.py --out data/fscil --k 3 --seeds 0 1 2 \
        --base-classes good 異物 --base-query-ratio 0.3 --copy-query

每個 (K, seed) 會產生一個資料夾，結構與原始訓練集相同，可以直接丟給訓練程式：

    data/fewshot/5shot_seed0/
    ├── support/good/、support/bad/<缺陷類別>/   每類 K 張（訓練用）
    ├── query/  ...                               其餘物件的所有圖（驗證用，需 --copy-query）
    └── manifest.csv                              每張圖屬於 support 還是 query
"""

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from image_recognition.data import CLASSES, scan_dataset
from image_recognition.fewshot import make_episode, max_k


def _dest(root: Path, label: str) -> Path:
    return root / "good" if label == "good" else root / "bad" / label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/train")
    ap.add_argument("--out", default="data/fewshot")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--copy-query", action="store_true", help="把 query 圖片也複製出來（檔案較大）")
    ap.add_argument("--base-classes", nargs="*", default=[], help="資料多的基礎類別，例如 good 異物")
    ap.add_argument("--base-query-ratio", type=float, default=0.3, help="基礎類別保留多少比例的物件給 query")
    ap.add_argument("--all-views", action="store_true",
                    help="少數類別的 K 個物件，把每個物件的所有光線／位置照片都放進 support")
    args = ap.parse_args()

    samples = scan_dataset(args.data_dir)
    print(f"共 {len(samples)} 張不重複圖片，K 最大可設 {max_k(samples)}")
    for k in args.k:
        for seed in args.seeds:
            ep = make_episode(samples, k, seed, args.base_classes, args.base_query_ratio, args.all_views)
            root = Path(args.out) / f"{k}shot_seed{seed}"
            if root.exists():
                shutil.rmtree(root)
            rows = []
            for split, items in (("support", ep.support), ("query", ep.query)):
                for s in items:
                    labels = "|".join(sorted(s.labels, key=CLASSES.index))
                    rows.append([split, s.primary_label, labels, s.group, str(s.path)])
                    if split == "support" or args.copy_query:
                        d = _dest(root / split, s.primary_label)
                        d.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(s.path, d / s.path.name)
            root.mkdir(parents=True, exist_ok=True)
            with (root / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["split", "label", "all_labels", "object_group", "source_path"])
                w.writerows(rows)
            q = Counter(s.primary_label for s in ep.query)
            sup = Counter(s.primary_label for s in ep.support)
            print(f"{root.name}: support " + "、".join(f"{c} {sup[c]}" for c in CLASSES))
            print(" " * len(root.name) + "  query   " + "、".join(f"{c} {q[c]}" for c in CLASSES))


if __name__ == "__main__":
    main()
