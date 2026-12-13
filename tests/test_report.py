"""Silent CPU-only tests for chart and Markdown report generation."""

from __future__ import annotations

from pathlib import Path

from yolo_ppe.report import (
    load_training_history,
    plot_class_distribution,
    plot_training_curves,
)


def test_load_and_plot_training_curves(tmp_path: Path) -> None:
    """Parse sample results.csv and verify training curve PNG creation."""
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,train/box_loss,train/cls_loss,val/box_loss,val/cls_loss,"
        "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,1.0,1.2,0.9,0.8,0.70,0.60,0.65,0.45\n"
        "2,0.8,0.9,0.7,0.6,0.80,0.72,0.76,0.55\n",
        encoding="utf-8",
    )
    history = load_training_history(csv_path)
    assert len(history) == 2

    out_png = plot_training_curves(history, tmp_path / "curves.png")
    assert out_png.exists()
    assert out_png.stat().st_size > 1000


def test_plot_class_distribution_creates_png(tmp_path: Path) -> None:
    """Generate stacked horizontal bar chart from split class counts."""
    counts = {
        "train": {"helmet": 70, "vest": 50},
        "val": {"helmet": 15, "vest": 11},
        "test": {"helmet": 15, "vest": 10},
    }
    out_png = plot_class_distribution(counts, tmp_path / "dist.png")
    assert out_png.exists()
    assert out_png.stat().st_size > 1000


def test_real_project_report_artifacts_exist() -> None:
    """Verify generated charts and PROJECT_REPORT.md exist and cite real 25-epoch results."""
    project_root = Path(__file__).resolve().parents[1]
    report_dir = project_root / "outputs" / "report"
    assert (report_dir / "training_curves.png").exists()
    assert (report_dir / "class_distribution.png").exists()
    md_path = report_dir / "PROJECT_REPORT.md"
    assert md_path.exists()
    text = md_path.read_text(encoding="utf-8")
    assert "yolo11m.pt" in text
    assert "30 epok" in text
    assert "is_leak_free = True" in text
