"""Acceptance tests for Step 1 (environment and YOLO Medium config readiness)."""

from __future__ import annotations

import pytest

from yolo_ppe.env_check import collect_environment_report, recommend_yolo_m_config


@pytest.mark.local_data
def test_environment_packages_and_cuda_ready() -> None:
    """Verify core libraries are importable and CUDA GPU is detected."""
    report = collect_environment_report()
    assert report.python_version
    assert report.torch_version
    assert report.ultralytics_version
    assert report.opencv_version
    assert report.imagehash_version
    assert report.sklearn_version
    assert report.cuda_available is True, (
        "CUDA GPU algilanamadi. PyTorch'un CUDA destekli surumunun "
        "(cu121) kurulu oldugunu dogrulayin."
    )
    assert report.gpu_name is not None
    assert report.vram_gb is not None and report.vram_gb > 0


def test_recommend_yolo_m_config_for_4gb_vram() -> None:
    """Verify 4 GB VRAM receives memory-safe YOLO Medium defaults."""
    cfg = recommend_yolo_m_config(vram_gb=4.0, epochs=30)
    assert cfg.model.endswith("m.pt")
    assert cfg.epochs > 20
    assert cfg.amp is True
    assert cfg.batch <= 8
    assert cfg.cache is False


def test_recommend_yolo_m_config_rejects_20_or_fewer_epochs() -> None:
    """Enforce the project rule of training for more than 20 epochs."""
    with pytest.raises(ValueError, match="20'den buyuk"):
        recommend_yolo_m_config(vram_gb=4.0, epochs=20)
