"""Ground-truth vs. prediction error analysis (TP/FP/FN + side-by-side visuals)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from yolo_ppe.download_data import CLASS_NAMES, IMAGE_EXTENSIONS
from yolo_ppe.validate_labels import parse_yolo_label_file


@dataclass(frozen=True)
class PixelBox:
    """Bounding box in absolute pixel xyxy coordinates."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0


def compute_iou(box_a: PixelBox, box_b: PixelBox) -> float:
    """Compute Intersection-over-Union (IoU) between two xyxy pixel boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def match_predictions_to_gt(
    gt_boxes: Sequence[PixelBox],
    pred_boxes: Sequence[PixelBox],
    iou_threshold: float = 0.50,
) -> Tuple[List[PixelBox], List[PixelBox], List[PixelBox], List[PixelBox]]:
    """Greedily match confidence-sorted predictions against same-class ground truth.

    Returns ``(matched_gt_tp, missed_gt_fn, matched_pred_tp, unmatched_pred_fp)``.
    """
    matched_gt_indices: set[int] = set()
    matched_pred_tp: List[PixelBox] = []
    unmatched_pred_fp: List[PixelBox] = []

    sorted_preds = sorted(pred_boxes, key=lambda b: b.confidence, reverse=True)
    for pred in sorted_preds:
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt in enumerate(gt_boxes):
            if idx in matched_gt_indices or gt.class_id != pred.class_id:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gt_indices.add(best_gt_idx)
            matched_pred_tp.append(pred)
        else:
            unmatched_pred_fp.append(pred)

    matched_gt_tp = [gt for idx, gt in enumerate(gt_boxes) if idx in matched_gt_indices]
    missed_gt_fn = [gt for idx, gt in enumerate(gt_boxes) if idx not in matched_gt_indices]
    return matched_gt_tp, missed_gt_fn, matched_pred_tp, unmatched_pred_fp


def _draw_boxes(
    image: np.ndarray,
    boxes: Sequence[PixelBox],
    color: Tuple[int, int, int],
    prefix: str,
    show_conf: bool = False,
) -> None:
    """Overlay labeled rectangles onto ``image`` in-place."""
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in (box.x1, box.y1, box.x2, box.y2))
        cname = CLASS_NAMES.get(box.class_id, str(box.class_id))
        text = f"{prefix}:{cname} {box.confidence:.2f}" if show_conf else f"{prefix}:{cname}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(image, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(
            image,
            text,
            (x1 + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def render_side_by_side_comparison(
    image_path: Path,
    matched_gt_tp: Sequence[PixelBox],
    missed_gt_fn: Sequence[PixelBox],
    matched_pred_tp: Sequence[PixelBox],
    unmatched_pred_fp: Sequence[PixelBox],
    output_path: Path,
    max_panel_width: int = 720,
) -> Path:
    """Create a side-by-side Ground Truth (left) vs. Prediction (right) error image."""
    orig = cv2.imread(str(image_path))
    if orig is None:
        raise ValueError(f"Goruntu okunamadi: {image_path}")

    left = orig.copy()
    right = orig.copy()

    # Left: Ground Truth (green=detected TP, red=missed FN)
    _draw_boxes(left, matched_gt_tp, color=(46, 180, 90), prefix="TP", show_conf=False)
    _draw_boxes(left, missed_gt_fn, color=(40, 40, 230), prefix="MISS", show_conf=False)

    # Right: Predictions (green=TP, magenta/orange=FP)
    _draw_boxes(right, matched_pred_tp, color=(46, 180, 90), prefix="TP", show_conf=True)
    _draw_boxes(right, unmatched_pred_fp, color=(0, 140, 255), prefix="FP", show_conf=True)

    h, w = orig.shape[:2]
    if w > max_panel_width:
        scale = max_panel_width / w
        new_size = (max_panel_width, int(round(h * scale)))
        left = cv2.resize(left, new_size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, new_size, interpolation=cv2.INTER_AREA)

    ph, pw = left.shape[:2]
    banner_h = 44
    canvas = np.zeros((ph + banner_h, pw * 2 + 8, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 35)
    canvas[banner_h : banner_h + ph, 0:pw] = left
    canvas[banner_h : banner_h + ph, pw + 8 : pw * 2 + 8] = right

    left_title = f"GROUND TRUTH | TP={len(matched_gt_tp)}  KACIRILAN(FN)={len(missed_gt_fn)}"
    right_title = f"YOLO11m TAHMIN | TP={len(matched_pred_tp)}  YANLIS(FP)={len(unmatched_pred_fp)}"
    cv2.putText(
        canvas, left_title, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        right_title,
        (pw + 20, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def run_test_error_analysis(
    weights_path: Path,
    split_dir: Path,
    output_dir: Path,
    conf: float = 0.25,
    iou_threshold: float = 0.50,
    imgsz: int = 640,
    num_visual_cases: int = 6,
    device: str | int | None = None,
) -> Dict[str, Any]:
    """Run TP/FP/FN audit on unseen test images and export side-by-side error visuals."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Agirlik dosyasi bulunamadi: {weights_path}")
    test_images_dir = split_dir / "images" / "test"
    test_labels_dir = split_dir / "labels" / "test"
    if not test_images_dir.exists() or not test_labels_dir.exists():
        raise FileNotFoundError(f"Test goruntu/etiket klasorleri bulunamadi: {split_dir}")

    all_images = sorted(
        p for p in test_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    image_paths = [p for p in all_images if (test_labels_dir / f"{p.stem}.txt").exists()]
    skipped_unlabeled = [p.name for p in all_images if not (test_labels_dir / f"{p.stem}.txt").exists()]
    if not image_paths:
        raise ValueError(f"Test klasorunde etiketli goruntu bulunamadi: {test_images_dir}")

    resolved_device: str | int = (
        device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    )
    model = YOLO(str(weights_path))
    per_class_counts: Dict[int, Dict[str, int]] = {
        cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASS_NAMES
    }
    weak_focus_classes = {6, 7, 8, 11}  # no_helmet, no_goggle, no_gloves, no_vest
    case_records: List[Dict[str, Any]] = []

    def _iter_predictions(paths: Sequence[Path], chunk_size: int = 4):
        for start in range(0, len(paths), chunk_size):
            chunk = paths[start : start + chunk_size]
            batch_results = model.predict(
                source=[str(p) for p in chunk],
                imgsz=imgsz,
                conf=conf,
                device=resolved_device,
                verbose=False,
            )
            yield from zip(chunk, batch_results)

    for img_path, res in _iter_predictions(image_paths, chunk_size=4):
        img_h, img_w = res.orig_shape
        lbl_path = test_labels_dir / f"{img_path.stem}.txt"
        gt_norm, _, _ = parse_yolo_label_file(lbl_path, num_classes=len(CLASS_NAMES))
        gt_boxes = [
            PixelBox(
                class_id=b.class_id,
                x1=(b.x_center - b.width / 2.0) * img_w,
                y1=(b.y_center - b.height / 2.0) * img_h,
                x2=(b.x_center + b.width / 2.0) * img_w,
                y2=(b.y_center + b.height / 2.0) * img_h,
            )
            for b in gt_norm
        ]

        pred_boxes: List[PixelBox] = []
        if res.boxes is not None:
            for cid, score, xyxy in zip(
                res.boxes.cls.tolist(),
                res.boxes.conf.tolist(),
                res.boxes.xyxy.tolist(),
            ):
                pred_boxes.append(
                    PixelBox(
                        class_id=int(cid),
                        x1=float(xyxy[0]),
                        y1=float(xyxy[1]),
                        x2=float(xyxy[2]),
                        y2=float(xyxy[3]),
                        confidence=float(score),
                    )
                )

        tp_gt, fn_gt, tp_pred, fp_pred = match_predictions_to_gt(
            gt_boxes, pred_boxes, iou_threshold=iou_threshold
        )

        for b in tp_gt:
            per_class_counts[b.class_id]["tp"] += 1
        for b in fn_gt:
            per_class_counts[b.class_id]["fn"] += 1
        for b in fp_pred:
            per_class_counts[b.class_id]["fp"] += 1

        weak_fn_count = sum(1 for b in fn_gt if b.class_id in weak_focus_classes)
        case_records.append(
            {
                "image_path": img_path,
                "image_name": img_path.name,
                "tp": len(tp_gt),
                "fp": len(fp_pred),
                "fn": len(fn_gt),
                "weak_fn": weak_fn_count,
                "missed_classes": sorted({CLASS_NAMES[b.class_id] for b in fn_gt}),
                "fp_classes": sorted({CLASS_NAMES[b.class_id] for b in fp_pred}),
                "tp_gt": tp_gt,
                "fn_gt": fn_gt,
                "tp_pred": tp_pred,
                "fp_pred": fp_pred,
            }
        )

    # Compute per-class Precision / Recall / F1 sorted by lowest F1 first
    per_class_summary: List[Dict[str, Any]] = []
    total_tp = total_fp = total_fn = 0
    for cid, c in per_class_counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_summary.append(
            {
                "class_id": cid,
                "class_name": CLASS_NAMES[cid],
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    per_class_summary.sort(key=lambda item: item["f1"])

    # Pick the most informative error cases (prioritize weak-class misses, avoid overly crowded 40-box scenes first)
    ranked_cases = sorted(
        [c for c in case_records if (c["fn"] + c["fp"]) > 0],
        key=lambda c: (c["weak_fn"] > 0, min(c["fn"], 6), c["fp"]),
        reverse=True,
    )

    visual_dir = output_dir / "comparisons"
    saved_comparisons: List[Dict[str, Any]] = []
    for idx, case in enumerate(ranked_cases[:num_visual_cases], start=1):
        out_img = visual_dir / f"compare_{idx:02d}_{case['image_name']}"
        render_side_by_side_comparison(
            image_path=case["image_path"],
            matched_gt_tp=case["tp_gt"],
            missed_gt_fn=case["fn_gt"],
            matched_pred_tp=case["tp_pred"],
            unmatched_pred_fp=case["fp_pred"],
            output_path=out_img,
        )
        saved_comparisons.append(
            {
                "file": str(out_img.resolve()),
                "image_name": case["image_name"],
                "tp": case["tp"],
                "fp": case["fp"],
                "fn": case["fn"],
                "missed_classes": case["missed_classes"],
                "fp_classes": case["fp_classes"],
            }
        )

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    report = {
        "weights": str(weights_path.resolve()),
        "split": "test",
        "num_test_images": len(image_paths),
        "skipped_unlabeled_images": skipped_unlabeled,
        "conf_threshold": conf,
        "iou_threshold": iou_threshold,
        "overall_micro": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "per_class_tp_fp_fn_hardest_first": per_class_summary,
        "comparison_visuals": saved_comparisons,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "error_analysis_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    """CLI entry point for unseen test-set TP/FP/FN error analysis."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Test kumesinde TP/FP/FN hata analizi ve yan yana GT-Tahmin gorselleri uretir."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_root / "runs" / "detect" / "yolo11m_ppe_30ep" / "weights" / "best.pt",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=project_root / "data" / "split",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "error_analysis",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--num-cases", type=int, default=6)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device_arg: str | int | None = args.device
    if device_arg is not None and device_arg.isdigit():
        device_arg = int(device_arg)

    report = run_test_error_analysis(
        weights_path=args.weights,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        conf=args.conf,
        iou_threshold=args.iou,
        num_visual_cases=args.num_cases,
        device=device_arg,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
