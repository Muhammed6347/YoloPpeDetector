"""Tests for Step 4 (group-based splitting and zero data leakage verification)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import pytest
import yaml

from yolo_ppe.download_data import CLASS_NAMES
from yolo_ppe.split_dataset import (
    assign_groups_to_splits,
    build_object_groups,
    fingerprint_dataset,
    verify_no_leakage,
)


def _save_patterned_image(path: Path, seed: int, brightness: float = 1.0, flip: bool = False) -> None:
    """Generate a distinct textured RGB image so perceptual hashes differ across unique objects."""
    rng = np.random.default_rng(seed)
    # Smooth low-frequency blocks + structure so pHash/dHash capture object identity stably
    base = rng.integers(30, 225, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB").resize((128, 128), resample=Image.Resampling.BILINEAR)
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if flip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=92)


def test_same_object_variants_stay_in_one_group_and_split(tmp_path: Path) -> None:
    """Exact copy, brightness-shifted copy, and flipped copy of the same object must not split."""
    raw = tmp_path / "raw"
    (raw / "labels" / "train").mkdir(parents=True)

    # Object 1: original + brighter variant + horizontally flipped variant
    _save_patterned_image(raw / "images" / "train" / "a_orig.jpg", seed=101, brightness=1.0)
    _save_patterned_image(raw / "images" / "train" / "b_bright.jpg", seed=101, brightness=1.15)
    _save_patterned_image(raw / "images" / "train" / "c_flip.jpg", seed=101, flip=True)
    for stem in ("a_orig", "b_bright", "c_flip"):
        (raw / "labels" / "train" / f"{stem}.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # 9 other distinct objects so train/val/test all receive groups
    for obj_idx in range(1, 10):
        stem = f"other_{obj_idx:02d}"
        _save_patterned_image(raw / "images" / "train" / f"{stem}.jpg", seed=200 + obj_idx)
        (raw / "labels" / "train" / f"{stem}.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    records = fingerprint_dataset(raw)
    rec_to_group, _ = build_object_groups(records)

    g_orig = rec_to_group["train__a_orig"]
    g_bright = rec_to_group["train__b_bright"]
    g_flip = rec_to_group["train__c_flip"]
    assert g_orig == g_bright == g_flip, "Ayni nesnenin varyasyonlari ayni gruba toplanmali!"

    rec_to_split = assign_groups_to_splits(records, rec_to_group, ratios=(0.6, 0.2, 0.2), seed=7)
    assert rec_to_split["train__a_orig"] == rec_to_split["train__b_bright"] == rec_to_split["train__c_flip"]

    manifest = [
        {
            "record_id": r.record_id,
            "split": rec_to_split[r.record_id],
            "group_id": rec_to_group[r.record_id],
            "sha256": r.sha256,
            "phash_hex": r.phash_hex,
            "phash_flip_hex": r.phash_flip_hex,
            "dhash_hex": r.dhash_hex,
            "dhash_flip_hex": r.dhash_flip_hex,
        }
        for r in records
    ]
    report = verify_no_leakage(manifest)
    assert report.is_leak_free is True


def test_verify_no_leakage_catches_injected_cross_split_leak(tmp_path: Path) -> None:
    """Deliberately placing two copies of one object into train and val must fail leakage check."""
    raw = tmp_path / "raw"
    (raw / "labels" / "train").mkdir(parents=True)
    _save_patterned_image(raw / "images" / "train" / "same_1.jpg", seed=55, brightness=1.0)
    _save_patterned_image(raw / "images" / "train" / "same_2.jpg", seed=55, brightness=1.1)
    (raw / "labels" / "train" / "same_1.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    (raw / "labels" / "train" / "same_2.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    records = fingerprint_dataset(raw)
    leaked_manifest = [
        {
            "record_id": records[0].record_id,
            "split": "train",
            "group_id": "fake_g1",
            "sha256": records[0].sha256,
            "phash_hex": records[0].phash_hex,
            "phash_flip_hex": records[0].phash_flip_hex,
            "dhash_hex": records[0].dhash_hex,
            "dhash_flip_hex": records[0].dhash_flip_hex,
        },
        {
            "record_id": records[1].record_id,
            "split": "val",
            "group_id": "fake_g2",
            "sha256": records[1].sha256,
            "phash_hex": records[1].phash_hex,
            "phash_flip_hex": records[1].phash_flip_hex,
            "dhash_hex": records[1].dhash_hex,
            "dhash_flip_hex": records[1].dhash_flip_hex,
        },
    ]
    report = verify_no_leakage(leaked_manifest)
    assert report.is_leak_free is False
    assert len(report.cross_split_near_duplicates) == 1


@pytest.mark.local_data
def test_real_split_dataset_is_leak_free_and_balanced() -> None:
    """Verify the generated data/split and configs/dataset.yaml have zero data leakage."""
    project_root = Path(__file__).resolve().parents[1]
    split_dir = project_root / "data" / "split"
    manifest_path = split_dir / "split_manifest.json"
    yaml_path = project_root / "configs" / "dataset.yaml"

    assert manifest_path.exists(), "split_manifest.json bulunamadi; once split_dataset calistirin."
    assert yaml_path.exists(), "configs/dataset.yaml bulunamadi."

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload["records"]
    report = verify_no_leakage(records)

    assert report.is_leak_free is True
    assert report.total_images == 1000
    assert report.shared_group_ids == []
    assert report.shared_sha256 == []
    assert report.cross_split_near_duplicates == []
    assert set(report.counts_by_split.keys()) == {"train", "val", "test"}
    assert report.counts_by_split["train"] > report.counts_by_split["val"] > 0
    assert report.counts_by_split["test"] > 0

    # Every one of the 12 classes must appear in train, val, and test
    for split_name in ("train", "val", "test"):
        present = {cid for r in records if r["split"] == split_name for cid in r["class_ids"]}
        assert present == set(CLASS_NAMES.keys()), (
            f"'{split_name}' kumesinde eksik siniflar var: {set(CLASS_NAMES.keys()) - present}"
        )

    # Validate generated portable Ultralytics dataset YAML (no hardcoded absolute path)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert "path" not in cfg
    assert cfg["train"].endswith("images/train")
    assert cfg["val"].endswith("images/val")
    assert cfg["test"].endswith("images/test")
    assert not Path(cfg["train"]).is_absolute()
    assert (yaml_path.parent / cfg["train"]).resolve().exists()
    assert len(cfg["names"]) == 12
