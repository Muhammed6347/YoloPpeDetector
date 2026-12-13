"""Lightweight silent unit tests for Step 6 (evaluation and inference helpers)."""

from __future__ import annotations

from pathlib import Path
import json

from PIL import Image
import pytest

from yolo_ppe.evaluate import (
    build_per_class_report,
    evaluate_on_test_split,
    predict_single_image,
    select_sample_images,
)


def test_select_sample_images_is_deterministic(tmp_path: Path) -> None:
    """Sampling test images with a fixed seed produces identical selections."""
    for idx in range(10):
        Image.new("RGB", (16, 16)).save(tmp_path / f"img_{idx:02d}.jpg", format="JPEG")

    first = select_sample_images(tmp_path, num_samples=4, seed=42)
    second = select_sample_images(tmp_path, num_samples=4, seed=42)
    assert len(first) == 4
    assert first == second


def test_select_sample_images_missing_dir_raises(tmp_path: Path) -> None:
    """Missing image directory raises a clear FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Goruntu klasoru bulunamadi"):
        select_sample_images(tmp_path / "missing")


def test_build_per_class_report_sorts_hardest_first() -> None:
    """Per-class AP table is sorted ascending by mAP50-95 so weakest classes appear first."""
    rows = build_per_class_report(
        class_indices=[0, 7, 10],
        ap50_values=[0.85, 0.50, 0.90],
        ap50_95_values=[0.62, 0.28, 0.71],
    )
    assert [r["class_name"] for r in rows] == ["no_goggle", "helmet", "forklift"]
    assert rows[0]["mAP50_95"] == 0.28


def test_missing_weights_raises_clear_error(tmp_path: Path) -> None:
    """Evaluating or predicting with missing weights fails early without starting GPU work."""
    with pytest.raises(FileNotFoundError, match="agirlik dosyasi bulunamadi"):
        evaluate_on_test_split(
            weights_path=tmp_path / "missing.pt",
            dataset_yaml=tmp_path / "dataset.yaml",
            manifest_path=tmp_path / "manifest.json",
            output_dir=tmp_path / "out",
        )
    with pytest.raises(FileNotFoundError, match="Agirlik dosyasi bulunamadi"):
        predict_single_image(
            weights_path=tmp_path / "missing.pt",
            image_path=tmp_path / "a.jpg",
            output_path=tmp_path / "out.jpg",
        )


@pytest.mark.local_data
def test_real_test_evaluation_report_exists_and_is_leak_free() -> None:
    """Verify the completed unseen test-set evaluation report and prediction visuals."""
    project_root = Path(__file__).resolve().parents[1]
    report_path = project_root / "outputs" / "test_eval" / "test_evaluation_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["split"] == "test"
    assert report["pre_flight_leakage_check"]["is_leak_free"] is True
    assert report["overall_metrics"]["mAP50"] > 0.5
    assert len(report["per_class_metrics_sorted_hardest_first"]) == 12
    assert len(report["sample_predictions"]) >= 1
    assert Path(report["sample_predictions"][0]).exists()
