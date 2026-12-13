"""Tests for Step 3 (automated structural and visual YOLO label auditing)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from yolo_ppe.download_data import DATASET_NAME
from yolo_ppe.validate_labels import (
    audit_dataset_labels,
    parse_yolo_label_file,
    render_label_audit_samples,
)


def _create_dummy_image(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    """Write a small valid RGB JPEG image for isolated unit tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 140, 160)).save(path, format="JPEG")


def test_parse_valid_yolo_labels(tmp_path: Path) -> None:
    """Valid normalized YOLO lines parse with zero critical errors."""
    lbl = tmp_path / "ok.txt"
    lbl.write_text("0 0.5 0.5 0.25 0.30\n5 0.2 0.3 0.1 0.2\n", encoding="utf-8")

    boxes, errors, warnings = parse_yolo_label_file(lbl, num_classes=12)
    assert len(boxes) == 2
    assert errors == []
    assert warnings == []


def test_parse_catches_invalid_format_class_and_range(tmp_path: Path) -> None:
    """Malformed lines, out-of-range class IDs, and bad coords are flagged as critical errors."""
    lbl = tmp_path / "bad.txt"
    lbl.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.2",            # missing height
                "99 0.5 0.5 0.2 0.2",       # invalid class id
                "1 1.2 0.5 0.2 0.2",        # xc > 1.0
                "1 0.5 0.5 0.0 0.2",        # zero width
                "abc 0.5 0.5 0.2 0.2",      # non-numeric
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    boxes, errors, _ = parse_yolo_label_file(lbl, num_classes=12)
    assert boxes == []
    issue_types = {e.issue_type for e in errors}
    assert issue_types == {
        "invalid_column_count",
        "invalid_class_id",
        "out_of_range_coords",
        "non_numeric_value",
    }


def test_parse_warns_on_duplicate_and_tiny_boxes(tmp_path: Path) -> None:
    """Duplicate boxes and tiny noisy boxes are reported as warnings."""
    lbl = tmp_path / "warn.txt"
    lbl.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "0 0.5 0.5 0.2 0.2\n"
        "1 0.1 0.1 0.01 0.01\n",
        encoding="utf-8",
    )

    boxes, errors, warnings = parse_yolo_label_file(lbl, num_classes=12)
    assert len(boxes) == 3
    assert errors == []
    warning_types = {w.issue_type for w in warnings}
    assert "duplicate_box" in warning_types
    assert "tiny_box" in warning_types


def test_audit_detects_missing_and_orphan_labels_and_renders_samples(tmp_path: Path) -> None:
    """Audit catches missing/orphan labels and draws bounding boxes on valid pairs."""
    ds = tmp_path / "mini"
    _create_dummy_image(ds / "images" / "train" / "img1.jpg")
    _create_dummy_image(ds / "images" / "train" / "img2.jpg")
    (ds / "labels" / "train").mkdir(parents=True)
    (ds / "labels" / "train" / "img1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (ds / "labels" / "train" / "orphan.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = audit_dataset_labels(ds)
    assert report.is_clean is False
    assert len(report.missing_label_files) == 1
    assert len(report.orphan_label_files) == 1

    rendered = render_label_audit_samples(ds, tmp_path / "out", num_samples=2, seed=42)
    assert len(rendered) == 1
    assert rendered[0].exists()


@pytest.mark.local_data
def test_real_construction_ppe_labels_have_no_critical_errors() -> None:
    """Verify the real downloaded Construction-PPE dataset has zero critical label errors."""
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw" / DATASET_NAME
    report = audit_dataset_labels(raw_dir)

    assert report.total_images == 1000
    assert report.total_label_files == 1000
    assert report.corrupt_images == []
    assert report.missing_label_files == []
    assert report.orphan_label_files == []
    assert report.critical_errors == []
    assert report.total_boxes > 0
