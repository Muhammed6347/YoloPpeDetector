"""Unseen test-set evaluation and single-image inference for trained YOLO Medium weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Sequence

import torch
from ultralytics import YOLO

from yolo_ppe.download_data import CLASS_NAMES, IMAGE_EXTENSIONS
from yolo_ppe.train import verify_split_manifest_before_training


def select_sample_images(
    images_dir: Path,
    num_samples: int = 8,
    seed: int = 42,
) -> List[Path]:
    """Deterministically pick sample images for qualitative prediction inspection."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Goruntu klasoru bulunamadi: {images_dir}")
    all_images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_images:
        raise ValueError(f"Klasorde desteklenen goruntu bulunamadi: {images_dir}")

    rng = random.Random(seed)
    count = min(num_samples, len(all_images))
    return sorted(rng.sample(all_images, count))


def build_per_class_report(
    class_indices: Sequence[int],
    ap50_values: Sequence[float],
    ap50_95_values: Sequence[float],
    class_names: Dict[int, str] | None = None,
) -> List[Dict[str, Any]]:
    """Format per-class AP50 and AP50-95 scores sorted from lowest to highest AP50-95."""
    names = class_names or CLASS_NAMES
    rows: List[Dict[str, Any]] = []
    for cid, ap50, ap in zip(class_indices, ap50_values, ap50_95_values):
        cid_int = int(cid)
        rows.append(
            {
                "class_id": cid_int,
                "class_name": names.get(cid_int, str(cid_int)),
                "mAP50": round(float(ap50), 5),
                "mAP50_95": round(float(ap), 5),
            }
        )
    rows.sort(key=lambda item: item["mAP50_95"])
    return rows


def evaluate_on_test_split(
    weights_path: Path,
    dataset_yaml: Path,
    manifest_path: Path,
    output_dir: Path,
    imgsz: int = 640,
    batch: int = 4,
    conf: float = 0.25,
    num_visual_samples: int = 8,
    device: str | int | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate trained YOLO Medium weights on the unseen ``test`` split and save visuals."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Egitilmis agirlik dosyasi bulunamadi: {weights_path}")
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"dataset.yaml bulunamadi: {dataset_yaml}")

    leakage_check = verify_split_manifest_before_training(manifest_path)
    resolved_device: str | int = (
        device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(dataset_yaml.resolve()),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=str(output_dir.resolve()),
        name="test_metrics",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    box = metrics.box
    per_class = build_per_class_report(
        class_indices=box.ap_class_index.tolist(),
        ap50_values=box.ap50.tolist(),
        ap50_95_values=box.ap.tolist(),
    )

    # Render qualitative predictions on unseen test samples
    test_images_dir = dataset_yaml.parent.parent / "data" / "split" / "images" / "test"
    saved_predictions: List[str] = []
    if test_images_dir.exists() and num_visual_samples > 0:
        sample_imgs = select_sample_images(
            test_images_dir, num_samples=num_visual_samples, seed=seed
        )
        pred_dir = output_dir / "sample_predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        results = model.predict(
            source=[str(p) for p in sample_imgs],
            imgsz=imgsz,
            conf=conf,
            device=resolved_device,
            verbose=False,
        )
        for img_path, res in zip(sample_imgs, results):
            out_img = pred_dir / f"pred_{img_path.name}"
            res.save(filename=str(out_img))
            saved_predictions.append(str(out_img.resolve()))

    report = {
        "weights": str(weights_path.resolve()),
        "dataset_yaml": str(dataset_yaml.resolve()),
        "split": "test",
        "device": str(resolved_device),
        "imgsz": imgsz,
        "pre_flight_leakage_check": leakage_check,
        "overall_metrics": {
            "precision": round(float(box.mp), 5),
            "recall": round(float(box.mr), 5),
            "mAP50": round(float(box.map50), 5),
            "mAP50_95": round(float(box.map), 5),
        },
        "per_class_metrics_sorted_hardest_first": per_class,
        "sample_predictions": saved_predictions,
    }

    report_path = output_dir / "test_evaluation_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def predict_single_image(
    weights_path: Path,
    image_path: Path,
    output_path: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | int | None = None,
) -> Dict[str, Any]:
    """Run inference on one image and save the annotated prediction."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Agirlik dosyasi bulunamadi: {weights_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Goruntu dosyasi bulunamadi: {image_path}")

    resolved_device: str | int = (
        device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    )
    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        device=resolved_device,
        verbose=False,
    )
    res = results[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    res.save(filename=str(output_path))

    detections: List[Dict[str, Any]] = []
    if res.boxes is not None:
        for cid, score, xyxy in zip(
            res.boxes.cls.tolist(),
            res.boxes.conf.tolist(),
            res.boxes.xyxy.tolist(),
        ):
            cid_int = int(cid)
            detections.append(
                {
                    "class_id": cid_int,
                    "class_name": CLASS_NAMES.get(cid_int, str(cid_int)),
                    "confidence": round(float(score), 4),
                    "bbox_xyxy": [round(float(v), 1) for v in xyxy],
                }
            )

    return {
        "image": str(image_path.resolve()),
        "output_image": str(output_path.resolve()),
        "num_detections": len(detections),
        "detections": detections,
    }


def main() -> None:
    """CLI entry point for unseen test-set evaluation or single-image prediction."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Egitilmis YOLO11m modelini test kumesinde degerlendirir veya tek goruntude tahmin yapar."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_root / "runs" / "detect" / "yolo11m_ppe_30ep" / "weights" / "best.pt",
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
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "test_eval",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default=None, help="Or. '0' veya 'cpu'")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Tek bir goruntude hizli tahmin yapmak icin goruntu yolu.",
    )
    args = parser.parse_args()

    device_arg: str | int | None = args.device
    if device_arg is not None and device_arg.isdigit():
        device_arg = int(device_arg)

    if args.image is not None:
        out_img = args.output_dir / f"single_{args.image.name}"
        payload = predict_single_image(
            weights_path=args.weights,
            image_path=args.image,
            output_path=out_img,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device_arg,
        )
    else:
        payload = evaluate_on_test_split(
            weights_path=args.weights,
            dataset_yaml=args.data,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            device=device_arg,
        )

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
