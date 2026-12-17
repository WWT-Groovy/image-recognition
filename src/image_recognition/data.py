"""資料讀取：掃描資料夾、建立標籤與「原圖分組」，以及 PyTorch Dataset。

預期的資料夾結構（與 train.zip 相同）：

    train/
    ├── good/
    └── bad/
        ├── 異物/
        ├── 水量異常/
        ├── 瓶身破損/
        ├── 瓶蓋未蓋/
        └── QR碼異常/

用 Windows 壓縮的 zip 在 Linux 解壓後，中文資料夾名稱可能變成 ``#U7570#U7269``
這種形式，這裡會自動轉回中文。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASSES: list[str] = ["good", "異物", "水量異常", "瓶身破損", "瓶蓋未蓋", "QR碼異常"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# MVTec AD 2 的檔名結尾是拍攝條件，例如 003_regular.png、003_shift_2.png。
# 同一個編號是同一個實體物件在不同光線／位置下拍的照片。
_VARIANT_RE = re.compile(r"_(regular|overexposed|underexposed|mixed|shift_\d+)$")
_COPY_SUFFIX_RE = re.compile(r"\s*\(\d+\)$")


def decode_zip_name(name: str) -> str:
    """把 ``#U7570#U7269`` 轉回 ``異物``。"""
    return re.sub(r"#U([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), name)


def sample_id(filename: str) -> str:
    """從檔名取出原圖編號：``000004__000004__002_mixed.png`` -> ``000004``。"""
    stem = _COPY_SUFFIX_RE.sub("", Path(filename).stem)
    stem = _VARIANT_RE.sub("", stem)
    return stem.split("__")[0]


@dataclass
class Sample:
    path: Path
    labels: set[str] = field(default_factory=set)
    group: int = -1
    synthetic: bool = False  # True：讀取 path 的良品圖後，隨機合成瓶身破損（見 synthetic.py）

    @property
    def primary_label(self) -> str:
        """單一標籤（給分層切分用）：有多個缺陷時取 CLASSES 順序中最後一個。"""
        defects = [c for c in CLASSES if c in self.labels and c != "good"]
        return defects[-1] if defects else "good"

    def target(self) -> np.ndarray:
        return np.array([1.0 if c in self.labels else 0.0 for c in CLASSES], dtype=np.float32)


def _class_dirs(root: Path) -> dict[str, Path]:
    dirs: dict[str, Path] = {}
    for d in root.iterdir():
        if not d.is_dir():
            continue
        name = decode_zip_name(d.name)
        if name == "good":
            dirs["good"] = d
        elif name == "bad":
            for sub in d.iterdir():
                if sub.is_dir():
                    dirs[decode_zip_name(sub.name)] = sub
        elif name in CLASSES:
            dirs[name] = d
    unknown = set(dirs) - set(CLASSES)
    if unknown:
        raise ValueError(f"不認識的類別資料夾：{sorted(unknown)}，可用類別：{CLASSES}")
    return dirs


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_dataset(root: str | Path) -> list[Sample]:
    """掃描資料集，回傳每張「不重複」圖片的樣本。

    - 內容完全相同的檔案（例如同時放在「瓶蓋未蓋」和「QR碼異常」的圖）合併成一筆，
      並帶有多個標籤。
    - ``group``：同一原圖編號、或內容相同的圖片屬於同一組。切分訓練／驗證時
      同一組必須在同一邊，不然驗證分數會偏高。
    """
    root = Path(root)
    by_hash: dict[str, Sample] = {}
    keys_of: dict[str, set[str]] = {}
    for cls, d in sorted(_class_dirs(root).items()):
        kind = "good" if cls == "good" else "bad"
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            h = _md5(p)
            s = by_hash.setdefault(h, Sample(path=p))
            s.labels.add(cls)
            keys_of.setdefault(h, set()).add(f"{kind}:{sample_id(p.name)}")

    # union-find：共用任何一個原圖編號的圖片放同一組
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for keys in keys_of.values():
        first, *rest = sorted(keys)
        for k in rest:
            parent[find(k)] = find(first)

    group_ids: dict[str, int] = {}
    samples = []
    for h, s in by_hash.items():
        if len(s.labels) > 1:
            s.labels.discard("good")  # 同一張圖同時在 good 和缺陷裡，以缺陷為準
        root_key = find(sorted(keys_of[h])[0])
        s.group = group_ids.setdefault(root_key, len(group_ids))
        samples.append(s)
    return sorted(samples, key=lambda s: str(s.path))


def summarize(samples: list[Sample]) -> str:
    lines = [f"不重複圖片：{len(samples)} 張，原圖組數：{len({s.group for s in samples})}"]
    for c in CLASSES:
        n = sum(c in s.labels for s in samples)
        g = len({s.group for s in samples if c in s.labels})
        lines.append(f"  {c:<8} {n:>4} 張  {g:>4} 組")
    multi = [s for s in samples if len(s.labels) > 1]
    if multi:
        lines.append(f"多標籤圖片：{len(multi)} 張")
        lines += [f"  {s.path.name}: {sorted(s.labels, key=CLASSES.index)}" for s in multi]
    return "\n".join(lines)


def group_kfold(samples: list[Sample], n_splits: int = 5, seed: int = 42):
    """依原圖分組、依主要類別分層的 K-fold。回傳 (train_idx, val_idx) 的 list。"""
    from sklearn.model_selection import StratifiedGroupKFold

    y = [CLASSES.index(s.primary_label) for s in samples]
    groups = [s.group for s in samples]
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(samples)), y, groups))


def load_image(path: str | Path):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


def torch_seed() -> int:
    """每個 DataLoader worker、每個 epoch 都不同的亂數種子（讓合成的裂痕每次都不一樣）。"""
    import torch

    return int(torch.randint(0, 2**31 - 1, (1,)).item())


def merge_similar_groups(samples: list[Sample], threshold: float = 0.93) -> list[Sample]:
    """依影像內容把「同一支管子」併成同一組。

    MVTec AD 2 同一支管子會在不同光線下各拍一張，而且檔名不一定看得出來
    （例如 024_mixed 和另一個資料夾的 000011__005_regular 其實是同一支）。
    這裡用邊緣圖的相似度（>= threshold）找出同一支管子，避免切分時一邊在訓練、一邊在驗證。
    """
    from PIL import ImageFilter

    def feat(p: Path) -> np.ndarray:
        from PIL import Image

        with Image.open(p) as im:
            g = im.convert("L").crop((250, 0, 1150, 1900)).reduce(6)
        a = np.asarray(g.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)
        gx = np.abs(np.diff(a, axis=1))[:-1]
        gy = np.abs(np.diff(a, axis=0))[:, :-1]
        v = np.log1p(np.sqrt(gx**2 + gy**2) / (np.sqrt(gx**2 + gy**2).mean() + 1e-6)).ravel()
        v -= v.mean()
        return v / np.linalg.norm(v)

    f = np.stack([feat(s.path) for s in samples]).astype(np.float32)
    sim = f @ f.T
    parent = {s.group: s.group for s in samples}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(*np.where(np.triu(sim, 1) >= threshold)):
        parent[find(samples[i].group)] = find(samples[j].group)
    ids: dict[int, int] = {}
    for s in samples:
        s.group = ids.setdefault(find(s.group), len(ids))
    return samples


class ImageDataset:
    """PyTorch Dataset：回傳 (影像張量, 多標籤向量)。"""

    def __init__(self, samples: list[Sample], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = load_image(s.path)
        if s.synthetic:
            from image_recognition.synthetic import make_broken

            rng = np.random.default_rng([torch_seed(), i])
            img = make_broken(img, rng)
        if self.transform is not None:
            img = self.transform(img)
        return img, s.target()
