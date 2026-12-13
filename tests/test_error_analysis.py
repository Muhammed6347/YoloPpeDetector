"""Unit and acceptance tests for TP/FP/FN matching and error analysis outputs."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import pytest

from yolo_ppe.error_analysis import (
    PixelBox,
    compute_iou,
    match_predictions_to_gt,
    render_side_by_side_comparison,
)


def test_compute_iou_exact_disjoint_and_partial() -> None:
    """Verify exact overlap, zero overlap, and partial overlap IoU values."""
    a = PixelBox(class_id=0, x1=0, y1=0, x2=10, y2=10)
    b = PixelBox(class_id=0, x1=0, y1=0, x2=10, y2=10)
    c = PixelBox(class_id=0, x1=20, y1=20, x2=30, y2=30)
    d = PixelBox(class_id=0, x1=5, y1=0, x2=15, y2=10)

    assert compute_iou(a, b) == 1.0
    assert compute_iou(a, c) == 0.0
    assert abs(compute_iou(a, d) - (50.0 / 150.0)) < 1e-6


def test_match_predictions_to_gt_separates_tp_fp_fn() -> None:
    """Greedy IoU matching classifies TP, wrong-class FP, duplicate FP, and missed FN."""
    gt = [
        PixelBox(class_id=0, x1=10, y1=10, x2=50, y2=50),
        PixelBox(class_id=7, x1=60, y1=60, x2=90, y2=90),  # will be missed (FN)
    ]
    preds = [
        PixelBox(class_id=0, x1=12, y1=12, x2=50, y2=50, confidence=0.92),  # TP
        PixelBox(class_id=0, x1=11, y1=11, x2=51, y2=51, confidence=0.60),  # duplicate -> FP
        PixelBox(class_id=2, x1=60, y1=60, x2=90, y2=90, confidence=0.80),  # wrong class -> FP
    ]

    tp_gt, fn_gt, tp_pred, fp_pred = match_predictions_to_gt(gt, preds, iou_threshold=0.50)
    assert len(tp_gt) == 1
    assert len(tp_pred) == 1
    assert len(fn_gt) == 1 and fn_gt[0].class_id == 7
    assert len(fp_pred) == 2


def test_render_side_by_side_comparison_creates_image(tmp_path: Path) -> None:
    """Render a side-by-side GT vs. Prediction image cleanly."""
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (200, 120), color=(90, 110, 130)).save(img_path, format="JPEG")

    out_path = render_side_by_side_comparison(
        image_path=img_path,
        matched_gt_tp=[PixelBox(0, 10, 10, 60, 60)],
        missed_gt_fn=[PixelBox(7, 80, 20, 110, 50)],
        matched_pred_tp=[PixelBox(0, 12, 12, 60, 60, 0.88)],
        unmatched_pred_fp=[PixelBox(2, 130, 30, 180, 90, 0.41)],
        output_path=tmp_path / "compare.jpg",
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


@pytest.mark.local_data
def test_real_error_analysis_report_exists() -> None:
    """Verify the completed unseen test-set TP/FP/FN error analysis artifacts."""
    project_root = Path(__file__).resolve().parents[1]
    report_path = project_root / "outputs" / "error_analysis" / "error_analysis_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["num_test_images"] == 150
    assert report["overall_micro"]["tp"] > 0
    assert len(report["per_class_tp_fp_fn_hardest_first"]) == 12
    assert len(report["comparison_visuals"]) >= 1
    assert Path(report["comparison_visuals"][0]["file"]).exists()
