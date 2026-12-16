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
