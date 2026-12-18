"""訓練與交叉驗證。

用法（在儲存庫根目錄執行）：

    # 依原圖分組做 5 折交叉驗證，印出每一類的召回率與混淆矩陣
    python -m image_recognition.training.train cv --config configs/default.yaml

    # 用全部資料訓練最終模型，存到 outputs/model.pt
    python -m image_recognition.training.train fit --config configs/default.yaml

    # 臨時改設定，例如改用少樣本的 linear_probe：
    python -m image_recognition.training.train cv --method linear_probe

少樣本（support / query）資料夾請用 image_recognition.training.fewshot_eval。
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from image_recognition.data import CLASSES, ImageDataset, Sample, group_kfold, scan_dataset, summarize
from image_recognition.evaluation import report
from image_recognition.model import build_feature_extractor, build_model, get_device
from image_recognition.transforms import eval_transform, train_transform


def load_config(path: str | Path, overrides: argparse.Namespace | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if overrides is not None:
        if overrides.method:
            cfg["method"] = overrides.method
        if overrides.data_dir:
            cfg["data"]["train_dir"] = overrides.data_dir
        if overrides.epochs:
            cfg["training"]["epochs"] = overrides.epochs
        if overrides.backbone:
            cfg["model"]["backbone"] = overrides.backbone
        if getattr(overrides, "synthetic_broken", None) is not None:
            cfg["training"]["synthetic_broken"] = overrides.synthetic_broken
        if getattr(overrides, "sampler", None):
            cfg["training"]["sampler"] = overrides.sampler
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(samples, transform, cfg, shuffle, sampler=None):
    t = cfg["training"]
    return DataLoader(
        ImageDataset(samples, transform),
        batch_size=t["batch_size"],
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=t["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def balanced_sampler(samples: list[Sample], seed: int) -> WeightedRandomSampler:
    """平衡取樣：每一類被抽到的機率相同（少數類別的圖會重複抽，搭配線上增強每次長得不一樣）。"""
    counts = Counter(s.primary_label for s in samples)
    weights = [1.0 / counts[s.primary_label] for s in samples]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(samples), replacement=True, generator=g)


# ---------------------------------------------------------------- finetune


def pos_weight(samples: list[Sample], max_weight: float) -> torch.Tensor:
    """每一類的 BCE 正樣本權重 = 負樣本數 / 正樣本數（照片越少權重越大）。"""
    y = np.stack([s.target() for s in samples])
    pos = y.sum(0).clip(min=1)
    return torch.tensor(((len(y) - pos) / pos).clip(max=max_weight), dtype=torch.float32)


def add_synthetic_broken(train: list[Sample], n: int, seed: int) -> list[Sample]:
    """從 train 的良品裡挑 n 張，標成「瓶身破損」，讀取時才隨機畫上裂痕或斷尖。"""
    goods = [s for s in train if s.labels == {"good"}]
    if not goods or n <= 0:
        return train
    rng = random.Random(seed)
    picks = [goods[rng.randrange(len(goods))] for _ in range(n)]
    return train + [Sample(path=g.path, labels={"瓶身破損"}, group=g.group, synthetic=True) for g in picks]


def fit_finetune(cfg: dict, train: list[Sample]) -> nn.Module:
    device = get_device()
    t = cfg["training"]
    train = add_synthetic_broken(train, int(t.get("synthetic_broken", 0)), t["seed"])
    model = build_model(cfg["model"]["backbone"], len(CLASSES), cfg["model"]["pretrained"]).to(device)
    balanced = t.get("sampler", "random") == "balanced"
    # 平衡取樣時每類出現次數已經差不多，不再加類別權重，避免同一件事加權兩次
    pw = None if balanced else pos_weight(train, t["max_pos_weight"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    sampler = balanced_sampler(train, t["seed"]) if balanced else None
    loader = _loader(train, train_transform(cfg["data"]["image_size"], cfg["data"].get("crop")), cfg, shuffle=True, sampler=sampler)
    for epoch in range(t["epochs"]):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        sched.step()
        print(f"  epoch {epoch + 1}/{t['epochs']}  loss {total / len(train):.4f}")
    return model


@torch.no_grad()
def predict_finetune(model: nn.Module, cfg: dict, samples: list[Sample]) -> np.ndarray:
    device = get_device()
    model.eval().to(device)
    loader = _loader(samples, eval_transform(cfg["data"]["image_size"], cfg["data"].get("crop")), cfg, shuffle=False)
    return np.concatenate([torch.sigmoid(model(x.to(device))).cpu().numpy() for x, _ in loader])


# ------------------------------------------------------------ linear probe


@torch.no_grad()
def extract_features(cfg: dict, samples: list[Sample], extractor: nn.Module | None = None) -> np.ndarray:
    device = get_device()
    if extractor is None:
        extractor = build_feature_extractor(cfg["model"]["backbone"], cfg["model"]["pretrained"])
    extractor.eval().to(device)
    loader = _loader(samples, eval_transform(cfg["data"]["image_size"], cfg["data"].get("crop")), cfg, shuffle=False)
    return np.concatenate([extractor(x.to(device)).cpu().numpy() for x, _ in loader])


def fit_linear_probe(feats: np.ndarray, train: list[Sample]):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = [CLASSES.index(s.primary_label) for s in train]
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, C=0.1))
    return clf.fit(feats, y)


def predict_linear_probe(clf, feats: np.ndarray) -> np.ndarray:
    probs = np.zeros((len(feats), len(CLASSES)), dtype=np.float32)
    probs[:, clf.classes_] = clf.predict_proba(feats)
    return probs


# --------------------------------------------------------------- prototype


def fit_prototype(feats: np.ndarray, train: list[Sample]) -> np.ndarray:
    """原型分類（Prototypical Network 的做法，用預訓練特徵、不需訓練）：

    每一類的原型 = 該類 support 特徵（L2 正規化後）的平均。
    """
    f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    protos = np.zeros((len(CLASSES), f.shape[1]), dtype=np.float32)
    for i, c in enumerate(CLASSES):
        idx = [j for j, s in enumerate(train) if c in s.labels]
        if idx:
            protos[i] = f[idx].mean(0)
    return protos / np.linalg.norm(protos, axis=1, keepdims=True).clip(min=1e-12)


def predict_prototype(protos: np.ndarray, feats: np.ndarray, temperature: float = 20.0) -> np.ndarray:
    """跟每個原型算餘弦相似度，再用 softmax 轉成機率。"""
    f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    logits = temperature * f @ protos.T
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def fit_and_predict(cfg: dict, train: list[Sample], test: list[Sample], feats_train=None, feats_test=None):
    """依 cfg["method"] 訓練並預測，回傳 (要存進 checkpoint 的內容, test 的機率)。"""
    method = cfg["method"]
    if method == "patchcore":
        from image_recognition.anomaly.patchcore import PatchCore

        pc = PatchCore(cfg.get("patchcore"))
        state = pc.fit(train)
        probs = pc.predict(test)[0] if test else None
        return {"patchcore": state}, probs
    if method in ("linear_probe", "prototype"):
        if feats_train is None:
            extractor = build_feature_extractor(cfg["model"]["backbone"], cfg["model"]["pretrained"])
            feats_train = extract_features(cfg, train, extractor)
            feats_test = extract_features(cfg, test, extractor) if test else None
        if method == "linear_probe":
            clf = fit_linear_probe(feats_train, train)
            probs = predict_linear_probe(clf, feats_test) if test else None
            return {"classifier": clf}, probs
        protos = fit_prototype(feats_train, train)
        probs = predict_prototype(protos, feats_test) if test else None
        return {"prototypes": protos}, probs
    model = fit_finetune(cfg, train)
    probs = predict_finetune(model, cfg, test) if test else None
    return {"state_dict": model.cpu().state_dict()}, probs


# --------------------------------------------------------------- commands


def cmd_cv(cfg: dict) -> None:
    samples = scan_dataset(cfg["data"]["train_dir"])
    print(summarize(samples))
    folds = group_kfold(samples, cfg["cv"]["n_splits"], cfg["training"]["seed"])
    probs = np.zeros((len(samples), len(CLASSES)), dtype=np.float32)
    feats = extract_features(cfg, samples) if cfg["method"] in ("linear_probe", "prototype") else None
    for k, (tr, va) in enumerate(folds):
        print(f"[fold {k + 1}/{len(folds)}] train {len(tr)}  val {len(va)}")
        set_seed(cfg["training"]["seed"] + k)
        _, probs[va] = fit_and_predict(
            cfg,
            [samples[i] for i in tr],
            [samples[i] for i in va],
            feats[tr] if feats is not None else None,
            feats[va] if feats is not None else None,
        )
    text = report(samples, probs)
    print(text)
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = f"cv_{cfg['method']}_{cfg['model']['backbone']}"
    (out / f"{name}.txt").write_text(text, encoding="utf-8")
    np.save(out / f"{name}_probs.npy", probs)
    print(f"報告已存到 {out / (name + '.txt')}")


def cmd_fit(cfg: dict) -> None:
    samples = scan_dataset(cfg["data"]["train_dir"])
    print(summarize(samples))
    set_seed(cfg["training"]["seed"])
    ckpt = {"config": cfg, "classes": CLASSES, "method": cfg["method"]}
    ckpt.update(fit_and_predict(cfg, samples, [])[0])
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "model.pt")
    print(f"模型已存到 {out / 'model.pt'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="6 類缺陷分類：訓練與交叉驗證")
    ap.add_argument("command", choices=["cv", "fit"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", choices=["finetune", "linear_probe", "prototype", "patchcore"])
    ap.add_argument("--data-dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--backbone")
    ap.add_argument("--sampler", choices=["random", "balanced"])
    ap.add_argument("--synthetic-broken", type=int, help="合成幾張瓶身破損加入訓練（0 = 不合成）")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args)
    {"cv": cmd_cv, "fit": cmd_fit}[args.command](cfg)


if __name__ == "__main__":
    main()
