"""少樣本（N-way K-shot）資料切分。

依 Wang et al. (2020) 的 N-way K-shot 定義：每一類只給 K 張已標註的圖當作
support set（訓練用），其餘圖片當作 query set（驗證用）。這裡 N = 6 類。

切分規則：
- **以物件為單位抽 shot**：MVTec AD 2 同一個編號有多張不同光線的照片，是同一個物件。
  每個 shot 是一個不同的物件，各取一張（優先取 ``regular`` 光線）。
- **query 不含 support 用過的物件**，不然等於拿訓練圖來考試。
- **K 不能超過該類物件數 - 1**，每類至少留一個物件給 query。
- 用多個隨機種子（episode）重複抽，最後看平均與標準差，避免剛好抽到好或壞的 shot。
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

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


def make_episode(samples: list[Sample], k_shot: int, seed: int) -> Episode:
    """抽出一組 support（每類 K 個不同物件，各 1 張）與 query（其餘物件的所有圖）。"""
    rng = random.Random(seed)
    by_class: dict[str, dict[int, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_class[s.primary_label][s.group].append(s)

    support: list[Sample] = []
    used_groups: set[int] = set()
    for c in CLASSES:
        # 已經被別的類別拿去當 support 的物件不能再用（多標籤圖會跨類別）
        groups = sorted(g for g in by_class[c] if g not in used_groups)
        if len(groups) <= k_shot:
            raise ValueError(f"「{c}」只有 {len(groups)} 個物件，K={k_shot} 會沒有 query，K 最大 {max_k(samples)}")
        for g in rng.sample(groups, k_shot):
            imgs = sorted(by_class[c][g], key=lambda s: (_preference(s), s.path.name))
            support.append(imgs[0])
            used_groups.add(g)

    query = [s for s in samples if s.group not in used_groups]
    return Episode(k_shot, seed, support, query)
