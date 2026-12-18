"""PatchCore 異常偵測（Roth et al., CVPR 2022），加上缺陷種類分類。

做法分兩階段：

1. **良品 / 不良**：用預訓練 CNN 中間層（layer2 + layer3）的每個小區塊特徵，把良品照片的
   區塊特徵存成「記憶庫」（用 coreset 挑代表性的一小部分）。新照片的每個區塊去記憶庫找最近的
   良品區塊，距離越遠越異常 → 得到異常熱圖，熱圖最大值就是整張圖的異常分數。
   只需要良品照片，不需要任何缺陷樣本。
2. **缺陷種類**：取熱圖最異常的幾個區塊的特徵（「異常長什麼樣子」）＋熱圖在各區域的強度
   （「異常在哪裡」），用 support 裡的缺陷圖做「多原型」分類：樣本多的類別（異物）用 k-means
   分成幾個原型，3-shot 的類別各一個原型，看離哪個原型最近。
   （試過邏輯迴歸，會被 130 張異物帶偏，少數類別幾乎都被判成異物。）

良品 / 不良的門檻：support 的良品圖分成幾份交叉計算分數（自己的分數不能用含自己的記憶庫算，
否則會是 0），再和 support 缺陷圖的分數一起找最好的門檻。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models
from torchvision import transforms as T

from image_recognition.data import CLASSES, Sample, load_image
from image_recognition.model import get_device
from image_recognition.transforms import IMAGENET_MEAN, IMAGENET_STD

DEFECTS = [c for c in CLASSES if c != "good"]

_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "wide_resnet50_2": (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.IMAGENET1K_V2),
}

DEFAULTS = {
    "backbone": "wide_resnet50_2",
    "image_size": [768, 368],  # [高, 寬]
    "crop": [250, 0, 1150, 1900],  # 原圖座標 [左, 上, 右, 下]，只留管子附近，提高有效解析度
    "proj_dim": 384,
    "coreset_ratio": 0.01,
    "n_calib_folds": 4,
    "top_k": 10,
    "grid": [6, 3],  # 熱圖區域統計的格數 [列, 欄]
    "prototypes_per_class": 3,  # 樣本數 >= 10 的類別用幾個原型
    "temperature": 20.0,
    "batch_size": 8,
    "seed": 0,
}


class _FeatureExtractor(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        fn, weights = _BACKBONES[backbone]
        self.net = fn(weights=weights).eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        f2 = n.layer2(n.layer1(x))
        f3 = n.layer3(f2)
        # 局部 3x3 平均，讓每個區塊帶一點周圍資訊（PatchCore 原論文的做法）
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1)  # [N, C, h, w]


def _greedy_coreset(x: torch.Tensor, n: int, seed: int, max_points: int = 200_000) -> torch.Tensor:
    """k-center greedy：每次挑離已選集合最遠的點，讓記憶庫用少量點覆蓋所有良品特徵。

    點太多時先隨機抽 ``max_points`` 個再做（CPU 上才跑得動）。
    """
    if n >= len(x):
        return torch.arange(len(x))
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(len(x), generator=g)[:max_points] if len(x) > max_points else torch.arange(len(x))
    proj = torch.randn(x.shape[1], 128, generator=g) / 128**0.5
    z = x[pool].float() @ proj
    zz = (z * z).sum(1)
    i = int(torch.randint(len(z), (1,), generator=g))
    idx = [i]
    dist = zz - 2 * (z @ z[i]) + zz[i]
    for _ in range(min(n, len(z)) - 1):
        i = int(dist.argmax())
        idx.append(i)
        dist = torch.minimum(dist, zz - 2 * (z @ z[i]) + zz[i])
    return pool[torch.tensor(idx)]


def _nn_dist(x: torch.Tensor, bank: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    out = []
    for i in range(0, len(x), chunk):
        out.append(torch.cdist(x[i : i + chunk].float(), bank.float()).min(1).values)
    return torch.cat(out)


def _blur(maps: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    k = int(4 * sigma + 1) | 1
    ax = torch.arange(k) - k // 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = (g / g.sum()).to(maps)
    m = maps[:, None]
    m = F.conv2d(F.pad(m, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    m = F.conv2d(F.pad(m, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))
    return m[:, 0]


class MultiPrototypeClassifier:
    """多原型最近鄰分類：每類一個或多個原型（k-means 中心），用餘弦相似度比較。"""

    def __init__(self, per_class: int = 3, min_samples: int = 10, temperature: float = 20.0, seed: int = 0):
        self.per_class, self.min_samples, self.temperature, self.seed = per_class, min_samples, temperature, seed

    def _norm(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)

    def fit(self, x: np.ndarray, y: list[str]) -> "MultiPrototypeClassifier":
        from sklearn.cluster import KMeans

        y = np.array(y)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        z = self._norm(x)
        self.classes_ = sorted(set(y), key=CLASSES.index)
        protos, labels = [], []
        for c in self.classes_:
            zc = z[y == c]
            if len(zc) >= self.min_samples and self.per_class > 1:
                cent = KMeans(self.per_class, n_init=10, random_state=self.seed).fit(zc).cluster_centers_
            else:
                cent = zc.mean(0, keepdims=True)
            protos.append(cent)
            labels += [c] * len(cent)
        p = np.concatenate(protos)
        self.prototypes = p / np.linalg.norm(p, axis=1, keepdims=True)
        self.proto_labels = np.array(labels)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        sim = self._norm(x) @ self.prototypes.T
        best = np.stack([sim[:, self.proto_labels == c].max(1) for c in self.classes_], 1)
        logits = self.temperature * best
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


@dataclass
class PatchCoreState:
    params: dict
    projection: torch.Tensor  # [C, proj_dim]
    bank: torch.Tensor  # [M, proj_dim] 良品記憶庫
    threshold: float = 0.0
    scale: float = 1.0
    classifier: object = None
    defect_classes: list[str] = field(default_factory=list)


class PatchCore:
    def __init__(self, params: dict | None = None):
        self.p = {**DEFAULTS, **(params or {})}
        self.device = get_device()
        self.extractor = _FeatureExtractor(self.p["backbone"]).to(self.device)
        h, w = self.p["image_size"]
        self.tf = T.Compose([T.Resize((h, w)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.projection: torch.Tensor | None = None
        self.state: PatchCoreState | None = None

    # ---------------------------------------------------------------- 特徵
    def _load(self, s: Sample) -> torch.Tensor:
        img = load_image(s.path)
        if self.p["crop"]:
            img = img.crop(tuple(self.p["crop"]))
        return self.tf(img)

    @torch.no_grad()
    def embed(self, samples: list[Sample]) -> torch.Tensor:
        """回傳 [N, h, w, proj_dim] 的區塊特徵（float16 存，省記憶體）。"""
        outs = []
        bs = self.p["batch_size"]
        for i in range(0, len(samples), bs):
            x = torch.stack([self._load(s) for s in samples[i : i + bs]]).to(self.device)
            f = self.extractor(x).permute(0, 2, 3, 1).cpu()  # [B, h, w, C]
            if self.projection is None:
                g = torch.Generator().manual_seed(self.p["seed"])
                self.projection = torch.randn(f.shape[-1], self.p["proj_dim"], generator=g) / self.p["proj_dim"] ** 0.5
            outs.append((f @ self.projection).half())
        return torch.cat(outs)

    def _build_bank(self, emb: torch.Tensor) -> torch.Tensor:
        flat = emb.reshape(-1, emb.shape[-1])
        n = max(1, int(len(flat) * self.p["coreset_ratio"]))
        return flat[_greedy_coreset(flat, n, self.p["seed"])].clone()

    def _maps(self, emb: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        n, h, w, d = emb.shape
        dist = _nn_dist(emb.reshape(-1, d), bank).reshape(n, h, w)
        return _blur(dist)

    def _descriptors(self, emb: torch.Tensor, maps: torch.Tensor) -> np.ndarray:
        """缺陷種類的特徵：最異常區塊的平均特徵 ＋ 各區域熱圖最大值 ＋ 整體分數。"""
        n, h, w, d = emb.shape
        k = self.p["top_k"]
        top = maps.reshape(n, -1).topk(k, dim=1).indices
        feat = torch.stack([emb[i].reshape(-1, d)[top[i]].float().mean(0) for i in range(n)])
        feat = F.normalize(feat, dim=1)
        grid = F.adaptive_max_pool2d(maps[:, None], tuple(self.p["grid"])).reshape(n, -1)
        score = maps.reshape(n, -1).max(1).values[:, None]
        return torch.cat([feat, torch.log1p(grid), torch.log1p(score)], 1).numpy()

    # ---------------------------------------------------------------- 訓練
    def fit(self, support: list[Sample], emb: torch.Tensor | None = None) -> PatchCoreState:
        from sklearn.model_selection import GroupKFold

        if emb is None:
            emb = self.embed(support)
        is_good = np.array([s.labels == {"good"} for s in support])
        good_idx = np.where(is_good)[0]
        bad_idx = np.where(~is_good)[0]
        if len(good_idx) < self.p["n_calib_folds"]:
            raise ValueError("support 的良品照片太少，PatchCore 至少需要幾張良品圖")

        # 1) 良品交叉計分：每一份用其他份建的記憶庫來算，得到「沒看過的良品」分數分布
        maps = torch.zeros(emb.shape[:3])
        groups = [support[i].group for i in good_idx]
        n_folds = min(self.p["n_calib_folds"], len(set(groups)))
        for tr, te in GroupKFold(n_splits=n_folds).split(good_idx, groups=groups):
            bank = self._build_bank(emb[good_idx[tr]])
            maps[good_idx[te]] = self._maps(emb[good_idx[te]], bank)
        # 2) 最終記憶庫：全部良品
        bank = self._build_bank(emb[good_idx])
        if len(bad_idx):
            maps[bad_idx] = self._maps(emb[bad_idx], bank)
        scores = maps.reshape(len(support), -1).max(1).values.numpy()

        # 3) 良品 / 不良門檻：讓「良品召回率」和「不良召回率」平均最高
        g, b = scores[good_idx], scores[bad_idx]
        cands = np.unique(np.concatenate([g, b]))
        bal = [((g < t).mean() + (b >= t).mean()) / 2 for t in cands] if len(b) else [0.0]
        threshold = float(cands[int(np.argmax(bal))]) if len(b) else float(np.quantile(g, 0.99))
        scale = float(np.std(g) + 1e-6)

        # 4) 缺陷種類分類器：只用 support 的缺陷圖
        clf, defect_classes = None, []
        if len(bad_idx):
            desc = self._descriptors(emb[bad_idx], maps[bad_idx])
            y = [support[i].primary_label for i in bad_idx]
            defect_classes = sorted(set(y), key=CLASSES.index)
            if len(defect_classes) > 1:
                clf = MultiPrototypeClassifier(
                    self.p["prototypes_per_class"], temperature=self.p["temperature"], seed=self.p["seed"]
                ).fit(desc, y)

        self.state = PatchCoreState(self.p, self.projection, bank, threshold, scale, clf, defect_classes)
        return self.state

    # ---------------------------------------------------------------- 預測
    @classmethod
    def from_state(cls, state: PatchCoreState) -> "PatchCore":
        pc = cls(state.params)
        pc.projection = state.projection
        pc.state = state
        return pc

    def predict(self, samples: list[Sample], emb: torch.Tensor | None = None):
        """回傳 (6 類分數 [N, 6], 異常熱圖 [N, h, w], 異常分數 [N])。

        6 類分數：good = 1 - P(不良)；最可能的缺陷 = P(不良)，其他缺陷依分類器信心等比例縮小。
        所以 P(不良) > 0.5 時，最高分一定是某種缺陷，否則是 good。
        """
        st = self.state
        if emb is None:
            emb = self.embed(samples)
        maps = self._maps(emb, st.bank)
        scores = maps.reshape(len(samples), -1).max(1).values.numpy()
        p_bad = 1 / (1 + np.exp(-(scores - st.threshold) / st.scale))
        probs = np.zeros((len(samples), len(CLASSES)), dtype=np.float32)
        probs[:, 0] = 1 - p_bad
        if st.classifier is not None:
            cp = st.classifier.predict_proba(self._descriptors(emb, maps))
            cp = cp / cp.max(1, keepdims=True)
            for j, c in enumerate(st.classifier.classes_):
                probs[:, CLASSES.index(c)] = p_bad * cp[:, j]
        elif st.defect_classes:
            probs[:, CLASSES.index(st.defect_classes[0])] = p_bad
        return probs, maps.numpy(), scores
