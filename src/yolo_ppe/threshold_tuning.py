"""Confidence threshold sweep on validation split (leak-free) with test verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

from yolo_ppe.download_data import CLASS_NAMES, IMAGE_EXTENSIONS
from yolo_ppe.error_analysis import PixelBox, match_predictions_to_gt
from yolo_ppe.validate_labels import parse_yolo_label_file

MISSING_PPE_CLASS_IDS = {6, 7, 8, 9, 11}
DEFAULT_THRESHOLDS: Tuple[float, ...] = (
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
)


def evaluate_predictions_at_threshold(
    gt_per_image: Sequence[Sequence[PixelBox]],
    raw_preds_per_image: Sequence[Sequence[PixelBox]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Evaluate cached low-threshold predictions filtered by ``conf_threshold``."""
    tp = fp = fn = 0
    miss_tp = miss_fp = miss_fn = 0

    for gt_boxes, raw_preds in zip(gt_per_image, raw_preds_per_image):
        filtered = [b for b in raw_preds if b.confidence >= conf_threshold]
        tp_gt, fn_gt, _, fp_pred = match_predictions_to_gt(
            gt_boxes, filtered, iou_threshold=iou_threshold
        )
        tp += len(tp_gt)
        fn += len(fn_gt)
        fp += len(fp_pred)

        miss_tp += sum(1 for b in tp_gt if b.class_id in MISSING_PPE_CLASS_IDS)
        miss_fn += sum(1 for b in fn_gt if b.class_id in MISSING_PPE_CLASS_IDS)
        miss_fp += sum(1 for b in fp_pred if b.class_id in MISSING_PPE_CLASS_IDS)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    m_prec = miss_tp / (miss_tp + miss_fp) if (miss_tp + miss_fp) > 0 else 0.0
    m_rec = miss_tp / (miss_tp + miss_fn) if (miss_tp + miss_fn) > 0 else 0.0
    m_f1 = (2 * m_prec * m_rec / (m_prec + m_rec)) if (m_prec + m_rec) > 0 else 0.0

    return {
        "conf": round(float(conf_threshold), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "missing_ppe_precision": round(m_prec, 4),
        "missing_ppe_recall": round(m_rec, 4),
        "missing_ppe_f1": round(m_f1, 4),
    }


def select_best_threshold(sweep_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the confidence threshold maximizing overall micro F1."""
    if not sweep_rows:
        raise ValueError("Eşik tarama listesi bos olamaz.")
    return max(sweep_rows, key=lambda r: (r["f1"], r["recall"]))


def _collect_split_predictions(
    model: YOLO,
    split_dir: Path,
    split_name: str,
    min_conf: float = 0.05,
    imgsz: int = 640,
    device: str | int = 0,
    chunk_size: int = 4,
) -> Tuple[List[List[PixelBox]], List[List[PixelBox]]]:
    """Run one low-threshold batched inference pass over a labeled split."""
    images_dir = split_dir / "images" / split_name
    labels_dir = split_dir / "labels" / split_name
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Split klasorleri bulunamadi: {images_dir}")

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and (labels_dir / f"{p.stem}.txt").exists()
    )
    if not image_paths:
        raise ValueError(f"Etiketli goruntu bulunamadi: {images_dir}")

    gt_all: List[List[PixelBox]] = []
    pred_all: List[List[PixelBox]] = []

    for start in range(0, len(image_paths), chunk_size):
        chunk = image_paths[start : start + chunk_size]
        batch_results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=min_conf,
            device=device,
            verbose=False,
        )
        for img_path, res in zip(chunk, batch_results):
            img_h, img_w = res.orig_shape
            gt_norm, _, _ = parse_yolo_label_file(
                labels_dir / f"{img_path.stem}.txt",
                num_classes=len(CLASS_NAMES),
            )
            gt_all.append(
                [
                    PixelBox(
                        class_id=b.class_id,
                        x1=(b.x_center - b.width / 2.0) * img_w,
                        y1=(b.y_center - b.height / 2.0) * img_h,
                        x2=(b.x_center + b.width / 2.0) * img_w,
                        y2=(b.y_center + b.height / 2.0) * img_h,
                    )
                    for b in gt_norm
                ]
            )
            preds: List[PixelBox] = []
            if res.boxes is not None:
                for cid, score, xyxy in zip(
                    res.boxes.cls.tolist(),
                    res.boxes.conf.tolist(),
                    res.boxes.xyxy.tolist(),
                ):
                    preds.append(
                        PixelBox(
                            class_id=int(cid),
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                            confidence=float(score),
                        )
                    )
            pred_all.append(preds)

    return gt_all, pred_all


def plot_threshold_curve(
    val_rows: Sequence[Dict[str, Any]],
    best_val_row: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot Precision, Recall, F1, and Missing-PPE Recall across confidence thresholds."""
    confs = [r["conf"] for r in val_rows]
    prec = [r["precision"] for r in val_rows]
    rec = [r["recall"] for r in val_rows]
    f1 = [r["f1"] for r in val_rows]
    miss_rec = [r["missing_ppe_recall"] for r in val_rows]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    ax.plot(confs, prec, marker="o", label="Precision (Tumu)", color="#27ae60", linewidth=2)
    ax.plot(confs, rec, marker="s", label="Recall (Tumu)", color="#8e44ad", linewidth=2)
    ax.plot(confs, f1, marker="^", label="F1 (Tumu)", color="#2980b9", linewidth=2.4)
    ax.plot(
        confs,
        miss_rec,
        marker="d",
        linestyle="--",
        label="Recall (Eksik KKD / no_*)",
        color="#c0392b",
        linewidth=2,
    )
    ax.axvline(
        best_val_row["conf"],
        color="#2c3e50",
        linestyle=":",
        linewidth=1.6,
        label=f"En iyi val F1={best_val_row['f1']:.4f} (conf={best_val_row['conf']:.2f})",
    )

    ax.set_title("Dogrulama (val) Kumesi Guven Esigi Optimizasyonu (IoU >= 0.50)")
    ax.set_xlabel("Guven Esigi (Confidence Threshold)")
    ax.set_ylabel("Skor (0 - 1)")
    ax.set_ylim(0.35, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def run_threshold_tuning(
    weights_path: Path,
    split_dir: Path,
    output_dir: Path,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    iou_threshold: float = 0.50,
    device: str | int | None = None,
) -> Dict[str, Any]:
    """Sweep thresholds on ``val``, pick optimal ``conf``, and verify on unseen ``test``."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Agirlik dosyasi bulunamadi: {weights_path}")

    resolved_device: str | int = (
        device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    )
    model = YOLO(str(weights_path))
    min_conf = max(0.01, min(thresholds) - 0.02)

    val_gt, val_preds = _collect_split_predictions(
        model, split_dir, "val", min_conf=min_conf, device=resolved_device
    )
    val_rows = [
        evaluate_predictions_at_threshold(val_gt, val_preds, c, iou_threshold=iou_threshold)
        for c in thresholds
    ]
    best_val = select_best_threshold(val_rows)

    # Verify the val-chosen threshold (plus default 0.25) on the unseen test split
    test_gt, test_preds = _collect_split_predictions(
        model, split_dir, "test", min_conf=min_conf, device=resolved_device
    )
    test_at_best = evaluate_predictions_at_threshold(
        test_gt, test_preds, best_val["conf"], iou_threshold=iou_threshold
    )
    test_at_default = evaluate_predictions_at_threshold(
        test_gt, test_preds, 0.25, iou_threshold=iou_threshold
    )

    curve_path = plot_threshold_curve(val_rows, best_val, output_dir / "threshold_curve.png")
    payload = {
        "weights": str(weights_path.resolve()),
        "selection_split": "val",
        "verification_split": "test",
        "iou_threshold": iou_threshold,
        "selected_best_conf_on_val": best_val,
        "test_verification_at_selected_conf": test_at_best,
        "test_verification_at_default_0_25": test_at_default,
        "val_sweep": val_rows,
        "threshold_curve_png": str(curve_path.resolve()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "threshold_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for leak-free validation confidence threshold tuning."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="val kumesinde guven esigi taramasi yapar ve test kumesinde dogrular."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_root / "runs" / "detect" / "yolo11m_ppe_30ep" / "weights" / "best.pt",
    )
    parser.add_argument("--split-dir", type=Path, default=project_root / "data" / "split")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs" / "report")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device_arg: str | int | None = args.device
    if device_arg is not None and device_arg.isdigit():
        device_arg = int(device_arg)

    result = run_threshold_tuning(
        weights_path=args.weights,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        device=device_arg,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
