"""Tests for Step 5 (YOLO Medium training guardrails and results parsing)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_ppe.train import (
    build_train_kwargs,
    parse_results_csv,
    validate_medium_model_name,
)


def test_validate_medium_model_name_accepts_m_and_rejects_others() -> None:
    """Only Medium (m) variants like yolo11m.pt or yolov8m.pt are accepted."""
    assert validate_medium_model_name("yolo11m.pt") == "yolo11m.pt"
    assert validate_medium_model_name("yolov8m.pt") == "yolov8m.pt"
    with pytest.raises(ValueError, match="YOLO Medium"):
        validate_medium_model_name("yolo11n.pt")
    with pytest.raises(ValueError, match="YOLO Medium"):
        validate_medium_model_name("yolov8s.pt")


def test_build_train_kwargs_enforces_more_than_20_epochs(tmp_path: Path) -> None:
    """Enforce epochs > 20 and patience >= 21 along with 4 GB VRAM safety flags."""
    cfg = build_train_kwargs(
        dataset_yaml=tmp_path / "dataset.yaml",
        project_dir=tmp_path / "runs",
        model_name="yolo11m.pt",
        epochs=30,
        batch=4,
        patience=30,
    )
    assert cfg["epochs"] == 30
    assert cfg["amp"] is True
    assert cfg["cache"] is False
    assert cfg["batch"] == 4

    with pytest.raises(ValueError, match="20 epoktan fazla"):
        build_train_kwargs(
            dataset_yaml=tmp_path / "dataset.yaml",
            project_dir=tmp_path / "runs",
            epochs=20,
        )

    with pytest.raises(ValueError, match="20 epoktan once"):
        build_train_kwargs(
            dataset_yaml=tmp_path / "dataset.yaml",
            project_dir=tmp_path / "runs",
            epochs=30,
            patience=10,
        )


def test_parse_results_csv_finds_best_epoch(tmp_path: Path) -> None:
    """Correctly parse Ultralytics CSV columns and select highest mAP50-95 epoch."""
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.50,0.40,0.45,0.22\n"
        "2,0.72,0.65,0.68,0.41\n"
        "3,0.70,0.64,0.67,0.39\n",
        encoding="utf-8",
    )
    parsed = parse_results_csv(csv_path)
    assert parsed["completed_epochs"] == 3
    assert parsed["best_epoch"] == 2
    assert parsed["best_val_metrics"]["mAP50_95"] == 0.41


@pytest.mark.local_data
def test_trained_yolo11m_artifacts_exist_after_training() -> None:
    """Skip before training; once train_summary.json exists, verify >20 epochs and weights."""
    project_root = Path(__file__).resolve().parents[1]
    summary_path = project_root / "outputs" / "train_summary.json"
    if not summary_path.exists():
        pytest.skip("Egitim henuz tamamlanmadi (outputs/train_summary.json yok).")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert Path(summary["best_weights"]).exists()
    assert Path(summary["last_weights"]).exists()
    assert Path(summary["results_csv"]).exists()
    assert summary["training_metrics"]["completed_epochs"] > 20
    assert summary["pre_flight_leakage_check"]["is_leak_free"] is True
