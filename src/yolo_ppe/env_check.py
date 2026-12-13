"""Runtime environment and GPU verification utilities for YOLO Medium training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import platform
from typing import Dict, Optional


@dataclass(frozen=True)
class EnvironmentReport:
    """Snapshot of the local Python, GPU, and core library environment."""

    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_version: Optional[str]
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    ultralytics_version: str
    opencv_version: str
    imagehash_version: str
    sklearn_version: str


@dataclass(frozen=True)
class YoloMediumConfig:
    """Recommended YOLO Medium training hyperparameters for a given VRAM budget."""

    model: str
    epochs: int
    imgsz: int
    batch: int
    amp: bool
    workers: int
    cache: bool


def _get_module_version(module_name: str) -> str:
    """Import a module and return its ``__version__`` attribute."""
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"Gerekli paket kurulu degil: '{module_name}'. "
            "Lutfen sanal ortama requirements.txt paketlerini kurun."
        ) from exc
    return str(getattr(module, "__version__", "unknown"))


def collect_environment_report() -> EnvironmentReport:
    """Collect installed package versions and CUDA GPU details."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch kurulu degil. CUDA 12.1 icin: "
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        ) from exc

    cuda_available = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)

    return EnvironmentReport(
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        cuda_available=cuda_available,
        cuda_version=torch.version.cuda,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        ultralytics_version=_get_module_version("ultralytics"),
        opencv_version=_get_module_version("cv2"),
        imagehash_version=_get_module_version("imagehash"),
        sklearn_version=_get_module_version("sklearn"),
    )


def recommend_yolo_m_config(vram_gb: Optional[float], epochs: int = 30) -> YoloMediumConfig:
    """Return safe YOLO11m training defaults tailored to GPU memory."""
    if epochs <= 20:
        raise ValueError(
            f"epochs degeri 20'den buyuk olmalidir (verilen: {epochs})."
        )

    if vram_gb is None or vram_gb <= 4.5:
        return YoloMediumConfig(
            model="yolo11m.pt",
            epochs=epochs,
            imgsz=640,
            batch=4,
            amp=True,
            workers=2,
            cache=False,
        )

    if vram_gb <= 8.5:
        return YoloMediumConfig(
            model="yolo11m.pt",
            epochs=epochs,
            imgsz=640,
            batch=8,
            amp=True,
            workers=4,
            cache=False,
        )

    return YoloMediumConfig(
        model="yolo11m.pt",
        epochs=epochs,
        imgsz=640,
        batch=16,
        amp=True,
        workers=4,
        cache=False,
    )


def format_report(report: EnvironmentReport) -> Dict[str, object]:
    """Combine environment metrics with recommended YOLO Medium defaults."""
    config = recommend_yolo_m_config(report.vram_gb)
    return {
        "environment": asdict(report),
        "recommended_yolo_m_config": asdict(config),
    }


def main() -> None:
    """Print the environment verification report as formatted JSON."""
    report = collect_environment_report()
    print(json.dumps(format_report(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
