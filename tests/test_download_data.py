"""Tests for Step 2 (raw dataset download and structure inspection)."""

from __future__ import annotations

from pathlib import Path

import pytest

from yolo_ppe.download_data import (
    CLASS_NAMES,
    DATASET_NAME,
    download_construction_ppe,
    inspect_raw_dataset,
)


def test_inspect_raw_dataset_missing_dir_raises(tmp_path: Path) -> None:
    """Raise a clear FileNotFoundError when the raw directory is absent."""
    with pytest.raises(FileNotFoundError, match="Ham veri seti klasoru bulunamadi"):
        inspect_raw_dataset(tmp_path / "nonexistent")


def test_inspect_raw_dataset_counts_splits(tmp_path: Path) -> None:
    """Count image and label files accurately across split subdirectories."""
    root = tmp_path / DATASET_NAME
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)

    (root / "images" / "train" / "a.jpg").write_bytes(b"fake")
    (root / "images" / "train" / "b.png").write_bytes(b"fake")
    (root / "images" / "val" / "c.jpg").write_bytes(b"fake")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "labels" / "val" / "c.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    summary = inspect_raw_dataset(root)
    assert summary.total_images == 3
    assert summary.total_labels == 2
    assert summary.images_by_split == {"train": 2, "val": 1}
    assert summary.labels_by_split == {"train": 1, "val": 1}
    assert summary.num_classes == len(CLASS_NAMES) == 12


def test_download_preserves_existing_raw_data(tmp_path: Path) -> None:
    """Do not re-download or overwrite when raw images already exist."""
    root = tmp_path / DATASET_NAME
    (root / "images" / "train").mkdir(parents=True)
    sentinel = root / "images" / "train" / "existing.jpg"
    sentinel.write_bytes(b"keep-me")

    returned = download_construction_ppe(raw_dir=tmp_path, force=False)
    assert returned == root.resolve()
    assert sentinel.read_bytes() == b"keep-me"


@pytest.mark.local_data
def test_downloaded_construction_ppe_ready() -> None:
    """Verify the actual downloaded Construction-PPE raw dataset is present."""
    project_root = Path(__file__).resolve().parents[1]
    raw_dataset_dir = project_root / "data" / "raw" / DATASET_NAME
    summary = inspect_raw_dataset(raw_dataset_dir)
    assert summary.total_images >= 500
    assert summary.total_labels >= 500
    assert summary.num_classes == 12
