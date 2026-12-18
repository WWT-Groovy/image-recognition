"""少樣本（N-way K-shot）資料切分。

依 Wang et al. (2020) 的 N-way K-shot 定義：每一類只給 K 張已標註的圖當作
support set（訓練用），其餘圖片當作 query set（驗證用）。這裡 N = 6 類。

切分規則：
- **以物件為單位抽 shot**：MVTec AD 2 同一個編號有多張不同光線的照片，是同一個物件。
  每個 shot 是一個不同的物件，各取一張（優先取 ``regular`` 光線）。
- **query 不含 support 用過的物件**，不然等於拿訓練圖來考試。
- **K 不能超過該類物件數 - 1**，每類至少留一個物件給 query。
- 用多個隨機種子（episode）重複抽，最後看平均與標準差，避免剛好抽到好或壞的 shot。

FSCIL 式切分（Zhang et al., 2025 的 base session ＋ few-shot 新類別）：
- ``base_classes``（例如 good、異物）資料多，當基礎類別：依物件保留 ``base_query_ratio``
  比例的物件給 query，其餘物件的**所有圖片**都進 support。
- 其他類別照樣只給 K-shot。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from image_recognition.data import CLASSES, Sample

_PREFERRED = ("_regular", "_mixed", "_overexposed", "_underexposed", "_shift")


@dataclass
class Episode:
    k_shot: int
    seed: int
    support: list[Sample]
    query: list[Sample]


def _preference(s: Sample) -> int:
    stem = s.path.stem
    for i, tag in enumerate(_PREFERRED):
        if tag in stem:
            return i
    return len(_PREFERRED)


def max_k(samples: list[Sample]) -> int:
    """每類至少留一個物件給 query 時，K 最大能設多少。"""
    groups = defaultdict(set)
    for s in samples:
        groups[s.primary_label].add(s.group)
    return min(len(groups[c]) for c in CLASSES) - 1


def make_episode(
    samples: list[Sample],
    k_shot: int,
    seed: int,
    base_classes: tuple[str, ...] | list[str] = (),
    base_query_ratio: float = 0.3,
    all_views: bool = False,
) -> Episode:
    """抽出一組 support 與 query（query 只含 support 沒用過的物件）。

    - 一般類別：support 是 K 個不同物件，各 1 張。
    - ``base_classes``：保留 ``base_query_ratio`` 比例的物件給 query，其餘物件的所有圖都進 support。
    - ``all_views=True``：一般類別一樣是 K 個物件，但每個物件不同光線／位置的照片全部放進 support。
      物件的抽法和 ``all_views=False`` 完全相同，query 也相同，方便比較。
    """
    unknown = set(base_classes) - set(CLASSES)
    if unknown:
        raise ValueError(f"不認識的基礎類別：{sorted(unknown)}")
    rng = random.Random(seed)
    by_class: dict[str, dict[int, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_class[s.primary_label][s.group].append(s)

    support: list[Sample] = []
    used_groups: set[int] = set()
    for c in CLASSES:
        # 已經被別的類別拿去當 support 的物件不能再用（多標籤圖會跨類別）
        groups = sorted(g for g in by_class[c] if g not in used_groups)
        if c in base_classes:
            n_query = max(1, round(len(groups) * base_query_ratio))
            for g in rng.sample(groups, len(groups) - n_query):
                support.extend(by_class[c][g])
                used_groups.add(g)
            continue
        if len(groups) <= k_shot:
            raise ValueError(f"「{c}」只有 {len(groups)} 個物件，K={k_shot} 會沒有 query，K 最大 {max_k(samples)}")
        for g in rng.sample(groups, k_shot):
            imgs = sorted(by_class[c][g], key=lambda s: (_preference(s), s.path.name))
            support.extend(imgs if all_views else imgs[:1])
            used_groups.add(g)

    query = [s for s in samples if s.group not in used_groups]
    return Episode(k_shot, seed, support, query)


def load_episode(episode_dir: str | Path) -> Episode:
    """讀取 make_fewshot_split.py 產生的資料夾（support/、query/、manifest.csv）。

    多標籤的圖在資料夾裡只放在一個類別底下，這裡會依 manifest 的 all_labels 補回所有標籤，
    評估時預測到其中任何一個都算對。
    """
    import csv
    import re

    from image_recognition.data import scan_dataset

    d = Path(episode_dir)
    support = scan_dataset(d / "support")
    query = scan_dataset(d / "query") if (d / "query").is_dir() else []
    manifest = d / "manifest.csv"
    if manifest.exists():
        labels_of: dict[tuple[str, str, str], set[str]] = {}
        with manifest.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = Path(row["source_path"].replace("\\", "/")).name
                labels_of[(row["split"], row["label"], name)] = set(row["all_labels"].split("|"))
        for split, items in (("support", support), ("query", query)):
            for s in items:
                key = (split, next(iter(s.labels)), s.path.name)
                s.labels |= labels_of.get(key, set())
    m = re.search(r"(\d+)shot_seed(\d+)", d.name)
    k, seed = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    return Episode(k, seed, support, query)
