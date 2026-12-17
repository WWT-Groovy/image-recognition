from pathlib import Path

import numpy as np
from PIL import Image

from image_recognition.data import CLASSES, decode_zip_name, sample_id, scan_dataset


def _img(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8), value, dtype=np.uint8)).save(path)


def test_decode_zip_name():
    assert decode_zip_name("#U7570#U7269") == "異物"
    assert decode_zip_name("QR#U78bc#U7570#U5e38") == "QR碼異常"


def test_sample_id():
    assert sample_id("003_shift_2 (2).png") == "003"
    assert sample_id("008_overexposed.png") == "008"
    assert sample_id("000004__000004__002_mixed.png") == "000004"


def test_scan_groups_and_multilabel(tmp_path):
    root = tmp_path / "train"
    _img(root / "good/000_regular.png", 10)
    _img(root / "good/000_overexposed.png", 20)  # 同一原圖 -> 同組
    _img(root / "good/001_regular.png", 30)
    _img(root / "bad/#U74f6#U84cb#U672a#U84cb/235_regular.png", 40)  # 瓶蓋未蓋
    _img(root / "bad/QR#U78bc#U7570#U5e38/235_regular.png", 40)  # 同一張圖也在 QR碼異常

    samples = scan_dataset(root)
    assert len(samples) == 4
    by_name = {}
    for s in samples:
        by_name.setdefault(s.path.name, []).append(s)
    multi = by_name["235_regular.png"][0]
    assert multi.labels == {"瓶蓋未蓋", "QR碼異常"}
    assert multi.target().tolist() == [1.0 if c in multi.labels else 0.0 for c in CLASSES]
    g = {s.path.name: s.group for s in samples}
    assert g["000_regular.png"] == g["000_overexposed.png"] != g["001_regular.png"]


def test_fewshot_episode_disjoint(tmp_path):
    from image_recognition.fewshot import make_episode

    root = tmp_path / "train"
    v = 0
    dirs = {"good": "good", "異物": "bad/異物", "水量異常": "bad/水量異常", "瓶身破損": "bad/瓶身破損",
            "瓶蓋未蓋": "bad/瓶蓋未蓋", "QR碼異常": "bad/QR碼異常"}
    for i, d in enumerate(dirs.values()):
        for obj in range(3):
            for variant in ("regular", "overexposed"):
                v += 1
                _img(root / d / f"{i}{obj:02d}_{variant}.png", v)
    samples = scan_dataset(root)
    ep = make_episode(samples, k_shot=2, seed=0)
    assert len(ep.support) == 12
    assert all(s.path.stem.endswith("regular") for s in ep.support)
    assert not {s.group for s in ep.support} & {s.group for s in ep.query}
    assert len(ep.query) == 6 * 2


def test_load_episode_restores_multilabel(tmp_path):
    import csv

    from image_recognition.fewshot import load_episode

    ep_dir = tmp_path / "3shot_seed1"
    _img(ep_dir / "support/good/000_regular.png", 1)
    _img(ep_dir / "query/bad/QR碼異常/235_regular.png", 2)
    with (ep_dir / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "all_labels", "object_group", "source_path"])
        w.writerow(["support", "good", "good", 0, "C:\\data\\good\\000_regular.png"])
        w.writerow(["query", "QR碼異常", "瓶蓋未蓋|QR碼異常", 1, "/x/bad/QR/235_regular.png"])
    ep = load_episode(ep_dir)
    assert (ep.k_shot, ep.seed) == (3, 1)
    assert ep.query[0].labels == {"瓶蓋未蓋", "QR碼異常"}


def test_prototype_predicts_nearest_class():
    from image_recognition.data import Sample
    from image_recognition.training.train import fit_prototype, predict_prototype

    feats = np.eye(len(CLASSES), dtype=np.float32) + 0.01
    train = [Sample(path=Path(f"{i}.png"), labels={c}) for i, c in enumerate(CLASSES)]
    protos = fit_prototype(feats, train)
    probs = predict_prototype(protos, feats)
    assert probs.argmax(1).tolist() == list(range(len(CLASSES)))
    assert np.allclose(probs.sum(1), 1)


def test_fscil_episode_uses_all_base_images(tmp_path):
    from image_recognition.fewshot import make_episode

    root = tmp_path / "train"
    v = 0
    dirs = {"good": ("good", 10), "異物": ("bad/異物", 10), "水量異常": ("bad/水量異常", 4),
            "瓶身破損": ("bad/瓶身破損", 4), "瓶蓋未蓋": ("bad/瓶蓋未蓋", 4), "QR碼異常": ("bad/QR碼異常", 4)}
    for i, (d, n_obj) in enumerate(dirs.values()):
        for obj in range(n_obj):
            for variant in ("regular", "overexposed"):
                v += 1
                _img(root / d / f"{i}{obj:02d}_{variant}.png", v)
    samples = scan_dataset(root)
    ep = make_episode(samples, k_shot=3, seed=0, base_classes=["good", "異物"], base_query_ratio=0.3)
    sup = [s.primary_label for s in ep.support]
    assert sup.count("good") == 7 * 2 and sup.count("異物") == 7 * 2  # 7 個物件的所有圖
    assert sup.count("水量異常") == 3
    assert not {s.group for s in ep.support} & {s.group for s in ep.query}
    q = [s.primary_label for s in ep.query]
    assert q.count("good") == 3 * 2 and q.count("水量異常") == 1 * 2


def test_all_views_same_objects_and_query(tmp_path):
    from image_recognition.fewshot import make_episode

    root = tmp_path / "train"
    v = 0
    for i, d in enumerate(["good", "bad/異物", "bad/水量異常", "bad/瓶身破損", "bad/瓶蓋未蓋", "bad/QR碼異常"]):
        for obj in range(5):
            for variant in ("regular", "overexposed", "shift_1"):
                v += 1
                _img(root / d / f"{i}{obj:02d}_{variant}.png", v)
    samples = scan_dataset(root)
    one = make_episode(samples, 2, seed=3, base_classes=["good"])
    allv = make_episode(samples, 2, seed=3, base_classes=["good"], all_views=True)
    assert {s.group for s in one.support} == {s.group for s in allv.support}
    assert [s.path for s in one.query] == [s.path for s in allv.query]
    assert sum(s.primary_label == "QR碼異常" for s in allv.support) == 2 * 3


def test_balanced_sampler_equalizes_classes():
    from collections import Counter

    from image_recognition.data import Sample
    from image_recognition.training.train import balanced_sampler

    train = [Sample(path=Path(f"g{i}.png"), labels={"good"}) for i in range(90)]
    train += [Sample(path=Path(f"q{i}.png"), labels={"QR碼異常"}) for i in range(3)]
    idx = list(balanced_sampler(train, seed=0))
    c = Counter(train[i].primary_label for i in idx)
    assert len(idx) == 93 and 0.3 < c["QR碼異常"] / len(idx) < 0.7


def test_multi_prototype_classifier_handles_imbalance():
    from image_recognition.anomaly.patchcore import MultiPrototypeClassifier

    rng = np.random.default_rng(0)
    # 「異物」很多且分成兩群，「QR碼異常」只有 3 個
    a = np.concatenate([rng.normal([5, 0, 0], 0.3, (60, 3)), rng.normal([0, 5, 0], 0.3, (60, 3))])
    q = rng.normal([0, 0, 5], 0.3, (3, 3))
    clf = MultiPrototypeClassifier(per_class=2).fit(np.concatenate([a, q]), ["異物"] * 120 + ["QR碼異常"] * 3)
    test = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5]], dtype=float)
    pred = [clf.classes_[i] for i in clf.predict_proba(test).argmax(1)]
    assert pred == ["異物", "異物", "QR碼異常"]


def test_combine_routes_classes():
    from image_recognition.ensemble import combine

    ft = np.array([[0.9, 0.1, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0], [0.9, 0, 0, 0, 0, 0]], dtype=np.float32)
    pc = np.array([[0.1, 0, 0, 0, 0, 0.9], [0.1, 0.9, 0, 0, 0, 0], [0.9, 0, 0, 0, 0, 0]], dtype=np.float32)
    out = combine(ft, pc, empty_tube=[False, False, True])
    assert [CLASSES[i] for i in out.argmax(1)] == ["QR碼異常", "異物", "水量異常"]
    assert np.allclose(out.sum(1), 1)


def test_add_synthetic_broken_marks_goods():
    from image_recognition.data import Sample
    from image_recognition.training.train import add_synthetic_broken

    train = [Sample(path=Path(f"g{i}.png"), labels={"good"}, group=i) for i in range(5)]
    train += [Sample(path=Path("x.png"), labels={"異物"}, group=9)]
    out = add_synthetic_broken(train, 4, seed=0)
    syn = [s for s in out if s.synthetic]
    assert len(out) == 10 and len(syn) == 4
    assert all(s.labels == {"瓶身破損"} and s.path.name.startswith("g") for s in syn)


def test_make_broken_changes_image():
    from PIL import Image

    from image_recognition.synthetic import add_crack

    a = np.full((1900, 1400), 220, dtype=np.uint8)
    a[:, 500:503] = 60  # 左管壁
    a[:, 900:903] = 60  # 右管壁
    img = Image.fromarray(a)
    out = np.asarray(add_crack(img, np.random.default_rng(0)))
    assert out.shape == a.shape and (out < 200).sum() > (a < 200).sum()
