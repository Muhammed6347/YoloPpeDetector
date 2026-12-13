"""YOLO Medium (m) training pipeline with pre-flight leakage checks and 4 GB VRAM defaults."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import torch
from ultralytics import YOLO

from yolo_ppe.split_dataset import verify_no_leakage

MEDIUM_MODEL_RE = re.compile(r"^yolo[\w-]*m\.pt$", re.IGNORECASE)


def validate_medium_model_name(model_name: str) -> str:
    """Ensure the selected pretrained weight file is a YOLO Medium (m) variant."""
    base_name = Path(model_name).name
    if not MEDIUM_MODEL_RE.match(base_name):
        raise ValueError(
            f"Bu projede YOLO Medium ('m') modeli gereklidir (or. 'yolo11m.pt' veya 'yolov8m.pt'); "
            f"verilen: '{model_name}'."
        )
    return model_name


def build_train_kwargs(
    dataset_yaml: Path,
    project_dir: Path,
    run_name: str = "yolo11m_ppe_30ep",
    model_name: str = "yolo11m.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 4,
    workers: int = 2,
    patience: int = 30,
    seed: int = 42,
    device: str | int = 0,
    exist_ok: bool = False,
) -> Dict[str, Any]:
    """Validate training constraints and build Ultralytics ``model.train`` arguments."""
    validate_medium_model_name(model_name)

    if epochs <= 20:
        raise ValueError(
            f"Egitim 20 epoktan fazla olmalidir (verilen epochs={epochs})."
        )
    if patience < 21:
        raise ValueError(
            f"Early stopping (patience={patience}) 20 epoktan once durdurmamalidir (en az 21 olmali)."
        )
    if imgsz < 320 or imgsz % 32 != 0:
        raise ValueError(f"imgsz 32'nin kati ve en az 320 olmalidir (verilen: {imgsz}).")
    if batch < 1:
        raise ValueError(f"batch en az 1 olmalidir (verilen: {batch}).")

    return {
        "data": str(dataset_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "amp": True,
        "workers": workers,
        "cache": False,
        "patience": patience,
        "close_mosaic": 10,
        "seed": seed,
        "deterministic": True,
        "device": device,
        "project": str(project_dir.resolve()),
        "name": run_name,
        "exist_ok": exist_ok,
        "plots": True,
        "verbose": True,
    }


def verify_split_manifest_before_training(manifest_path: Path) -> Dict[str, Any]:
    """Run an independent leakage audit on ``split_manifest.json`` before training starts."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Bolme kaydi bulunamadi: {manifest_path}. Once split_dataset modulunu calistirin."
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    report = verify_no_leakage(records)
    if not report.is_leak_free:
        raise RuntimeError(
            "Egitim iptal edildi: Veri setinde splitler arasi sizinti tespit edildi! "
            f"Ortak gruplar={len(report.shared_group_ids)}, "
            f"yakin kopyalar={len(report.cross_split_near_duplicates)}."
        )
    return {
        "is_leak_free": report.is_leak_free,
        "counts_by_split": report.counts_by_split,
        "unique_groups_by_split": report.unique_groups_by_split,
    }


def parse_results_csv(results_csv: Path) -> Dict[str, Any]:
    """Extract completed epoch count and best validation metrics from Ultralytics ``results.csv``."""
    if not results_csv.exists():
        raise FileNotFoundError(f"Ultralytics results.csv bulunamadi: {results_csv}")

    rows: List[Dict[str, str]] = []
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            if cleaned:
                rows.append(cleaned)

    if not rows:
        raise ValueError(f"results.csv bos: {results_csv}")

    def _f(row: Dict[str, str], key: str) -> float:
        return float(row[key])

    best_row = max(rows, key=lambda r: _f(r, "metrics/mAP50-95(B)"))
    last_row = rows[-1]

    return {
        "completed_epochs": len(rows),
        "best_epoch": int(float(best_row["epoch"])),
        "best_val_metrics": {
            "precision": round(_f(best_row, "metrics/precision(B)"), 5),
            "recall": round(_f(best_row, "metrics/recall(B)"), 5),
            "mAP50": round(_f(best_row, "metrics/mAP50(B)"), 5),
            "mAP50_95": round(_f(best_row, "metrics/mAP50-95(B)"), 5),
        },
        "last_epoch_val_metrics": {
            "epoch": int(float(last_row["epoch"])),
            "precision": round(_f(last_row, "metrics/precision(B)"), 5),
            "recall": round(_f(last_row, "metrics/recall(B)"), 5),
            "mAP50": round(_f(last_row, "metrics/mAP50(B)"), 5),
            "mAP50_95": round(_f(last_row, "metrics/mAP50-95(B)"), 5),
        },
    }


def export_training_summary(
    run_dir: Path,
    manifest_path: Path,
    summary_output_path: Path,
    model_name: str = "yolo11m.pt",
    hyperparameters: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build and write ``train_summary.json`` from an existing Ultralytics run directory."""
    results_csv = run_dir / "results.csv"
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"En iyi agirlik dosyasi bulunamadi: {best_weights}")

    leakage_check = verify_split_manifest_before_training(manifest_path)
    metrics_summary = parse_results_csv(results_csv)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else None
    )

    summary = {
        "model": model_name,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "hyperparameters": hyperparameters or {},
        "pre_flight_leakage_check": leakage_check,
        "save_dir": str(run_dir.resolve()),
        "best_weights": str(best_weights.resolve()),
        "last_weights": str(last_weights.resolve()),
        "results_csv": str(results_csv.resolve()),
        "training_metrics": metrics_summary,
    }

    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def train_yolo_medium(
    dataset_yaml: Path,
    manifest_path: Path,
    project_dir: Path,
    summary_output_path: Path,
    run_name: str = "yolo11m_ppe_30ep",
    model_name: str = "yolo11m.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 4,
    workers: int = 2,
    patience: int = 30,
    seed: int = 42,
    exist_ok: bool = False,
    resume_checkpoint: Path | None = None,
) -> Dict[str, Any]:
    """Verify leakage-free split, train or resume YOLO Medium on CUDA GPU, and save summary."""
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"dataset.yaml bulunamadi: {dataset_yaml}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU algilanamadi. RTX 3050 ile egitim icin PyTorch CUDA kurulumunu dogrulayin."
        )

    verify_split_manifest_before_training(manifest_path)

    if resume_checkpoint is not None:
        if not resume_checkpoint.exists():
            raise FileNotFoundError(
                f"Devam edilecek checkpoint bulunamadi: {resume_checkpoint}"
            )
        model = YOLO(str(resume_checkpoint))
        model.train(resume=True)
        save_dir = Path(model.trainer.save_dir)
    else:
        train_kwargs = build_train_kwargs(
            dataset_yaml=dataset_yaml,
            project_dir=project_dir,
            run_name=run_name,
            model_name=model_name,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            patience=patience,
            seed=seed,
            device=0,
            exist_ok=exist_ok,
        )
        model = YOLO(model_name)
        model.train(**train_kwargs)
        save_dir = Path(model.trainer.save_dir)

    return export_training_summary(
        run_dir=save_dir,
        manifest_path=manifest_path,
        summary_output_path=summary_output_path,
        model_name=model_name,
        hyperparameters={
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "amp": True,
            "workers": workers,
            "patience": patience,
            "close_mosaic": 10,
            "seed": seed,
            "resumed_from": str(resume_checkpoint.resolve()) if resume_checkpoint else None,
        },
    )


def main() -> None:
    """CLI entry point for YOLO Medium training."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="YOLO Medium (yolo11m.pt) ile >20 epok KKD nesne tespiti egitimi."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=project_root / "configs" / "dataset.yaml",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "split" / "split_manifest.json",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=project_root / "runs" / "detect",
    )
    parser.add_argument("--name", type=str, default="yolo11m_ppe_30ep")
    parser.add_argument("--model", type=str, default="yolo11m.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Yarim kalan egitime last.pt checkpoint dosyasindan devam eder.",
    )
    parser.add_argument(
        "--export-only",
        type=Path,
        default=None,
        help="Egitim baslatmadan mevcut run klasorunden train_summary.json uretir.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=project_root / "outputs" / "train_summary.json",
    )
    args = parser.parse_args()

    if args.export_only is not None:
        summary = export_training_summary(
            run_dir=args.export_only,
            manifest_path=args.manifest,
            summary_output_path=args.summary_out,
            model_name=args.model,
            hyperparameters={
                "planned_epochs": args.epochs,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "amp": True,
                "workers": args.workers,
                "patience": args.patience,
                "close_mosaic": 10,
                "seed": args.seed,
            },
        )
    else:
        summary = train_yolo_medium(
            dataset_yaml=args.data,
            manifest_path=args.manifest,
            project_dir=args.project,
            summary_output_path=args.summary_out,
            run_name=args.name,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            patience=args.patience,
            seed=args.seed,
            exist_ok=args.exist_ok,
            resume_checkpoint=args.resume_from,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
