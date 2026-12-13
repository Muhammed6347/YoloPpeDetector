"""Unit and local acceptance tests for confidence threshold tuning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_ppe.error_analysis import PixelBox
from yolo_ppe.threshold_tuning import (
    evaluate_predictions_at_threshold,
    plot_threshold_curve,
    select_best_threshold,
)


def test_evaluate_predictions_at_threshold_filters_low_conf_fp() -> None:
    """Raising threshold drops low-confidence FP and improves precision/F1."""
    gt = [[PixelBox(0, 10, 10, 50, 50), PixelBox(6, 60, 60, 90, 90)]]
    preds = [
        [
            PixelBox(0, 10, 10, 50, 50, confidence=0.90),  # TP
            PixelBox(6, 60, 60, 90, 90, confidence=0.70),  # TP (missing PPE)
            PixelBox(2, 120, 120, 150, 150, confidence=0.20),  # low-conf FP
        ]
    ]

    low = evaluate_predictions_at_threshold(gt, preds, conf_threshold=0.15)
    mid = evaluate_predictions_at_threshold(gt, preds, conf_threshold=0.35)

    assert low["tp"] == 2 and low["fp"] == 1 and low["fn"] == 0
    assert mid["tp"] == 2 and mid["fp"] == 0 and mid["fn"] == 0
    assert mid["f1"] == 1.0
    assert mid["missing_ppe_recall"] == 1.0


def test_select_best_threshold_and_plot(tmp_path: Path) -> None:
    """Select max-F1 row and save threshold curve PNG cleanly."""
    rows = [
        {"conf": 0.20, "precision": 0.78, "recall": 0.86, "f1": 0.818, "missing_ppe_recall": 0.72},
        {"conf": 0.35, "precision": 0.89, "recall": 0.82, "f1": 0.854, "missing_ppe_recall": 0.66},
        {"conf": 0.55, "precision": 0.94, "recall": 0.70, "f1": 0.802, "missing_ppe_recall": 0.50},
    ]
    best = select_best_threshold(rows)
    assert best["conf"] == 0.35

    png = plot_threshold_curve(rows, best, tmp_path / "curve.png")
    assert png.exists() and png.stat().st_size > 1000


@pytest.mark.local_data
def test_real_threshold_sweep_artifacts_exist() -> None:
    """Verify real val-selected threshold sweep JSON and chart exist."""
    project_root = Path(__file__).resolve().parents[1]
    report_dir = project_root / "outputs" / "report"
    json_path = report_dir / "threshold_sweep.json"
    assert json_path.exists()
    assert (report_dir / "threshold_curve.png").exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["selection_split"] == "val"
    assert data["verification_split"] == "test"
    assert 0.10 <= data["selected_best_conf_on_val"]["conf"] <= 0.65
