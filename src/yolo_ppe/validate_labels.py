"""Automated structural, geometric, and visual label auditing for YOLO datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from yolo_ppe.download_data import CLASS_NAMES, DATASET_NAME, IMAGE_EXTENSIONS

BOUND_TOLERANCE = 1e-4
TINY_BOX_AREA_THRESHOLD = 0.0005  # 0.05% of image area


@dataclass(frozen=True)
class BoundingBox:
    """Single parsed YOLO normalized bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def area(self) -> float:
        """Normalized area in [0, 1]."""
        return self.width * self.height


@dataclass(frozen=True)
class LabelIssue:
    """Single detected structural or geometric issue in a label file."""

    file: str
    line_number: int
    issue_type: str
    detail: str


@dataclass
class LabelAuditReport:
    """Aggregated audit report for a YOLO dataset."""

    dataset_dir: str
    total_images: int
    total_label_files: int
    corrupt_images: List[str] = field(default_factory=list)
    missing_label_files: List[str] = field(default_factory=list)
    orphan_label_files: List[str] = field(default_factory=list)
    empty_label_files: List[str] = field(default_factory=list)
    total_boxes: int = 0
    boxes_per_class: Dict[str, int] = field(default_factory=dict)
    images_per_class: Dict[str, int] = field(default_factory=dict)
    critical_errors: List[LabelIssue] = field(default_factory=list)
    warnings: List[LabelIssue] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """Return True when there are zero critical errors and zero corrupt/missing files."""
        return (
            len(self.corrupt_images) == 0
            and len(self.missing_label_files) == 0
            and len(self.orphan_label_files) == 0
            and len(self.critical_errors) == 0
        )


def parse_yolo_label_file(
    label_path: Path,
    num_classes: int,
    relative_name: Optional[str] = None,
) -> Tuple[List[BoundingBox], List[LabelIssue], List[LabelIssue]]:
    """Parse one YOLO ``.txt`` file and separate critical errors from warnings."""
    display_name = relative_name or str(label_path)
    boxes: List[BoundingBox] = []
    errors: List[LabelIssue] = []
    warnings: List[LabelIssue] = []
    seen_boxes: set[Tuple[int, float, float, float, float]] = set()

    text = label_path.read_text(encoding="utf-8")
    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="invalid_column_count",
                    detail=f"5 sutun beklenirken {len(parts)} sutun bulundu: '{line}'",
                )
            )
            continue

        try:
            class_id_float = float(parts[0])
            if not class_id_float.is_integer():
                raise ValueError("class_id tam sayi degil")
            class_id = int(class_id_float)
            xc, yc, w, h = (float(v) for v in parts[1:5])
        except ValueError as exc:
            errors.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="non_numeric_value",
                    detail=f"Sayisal ayristirma hatasi ({exc}): '{line}'",
                )
            )
            continue

        if any(np.isnan(v) or np.isinf(v) for v in (xc, yc, w, h)):
            errors.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="nan_or_inf",
                    detail=f"NaN/Inf koordinat bulundu: '{line}'",
                )
            )
            continue

        if not (0 <= class_id < num_classes):
            errors.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="invalid_class_id",
                    detail=f"Gecersiz class_id={class_id} (gecerli aralik: 0..{num_classes - 1})",
                )
            )
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="out_of_range_coords",
                    detail=f"Normalize aralik disi koordinat: xc={xc}, yc={yc}, w={w}, h={h}",
                )
            )
            continue

        x1 = xc - w / 2.0
        y1 = yc - h / 2.0
        x2 = xc + w / 2.0
        y2 = yc + h / 2.0
        if (
            x1 < -BOUND_TOLERANCE
            or y1 < -BOUND_TOLERANCE
            or x2 > 1.0 + BOUND_TOLERANCE
            or y2 > 1.0 + BOUND_TOLERANCE
        ):
            warnings.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="box_exceeds_image_bounds",
                    detail=f"Kutu goruntu sinirini asiyor: [{x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}]",
                )
            )

        signature = (class_id, round(xc, 4), round(yc, 4), round(w, 4), round(h, 4))
        if signature in seen_boxes:
            warnings.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="duplicate_box",
                    detail=f"Yinelenen kutu tespit edildi: {signature}",
                )
            )
        seen_boxes.add(signature)

        box = BoundingBox(class_id=class_id, x_center=xc, y_center=yc, width=w, height=h)
        if box.area < TINY_BOX_AREA_THRESHOLD:
            warnings.append(
                LabelIssue(
                    file=display_name,
                    line_number=line_idx,
                    issue_type="tiny_box",
                    detail=f"Cok kucuk kutu alani={box.area:.6f} (class_id={class_id})",
                )
            )

        boxes.append(box)

    return boxes, errors, warnings


def _collect_image_label_pairs(
    dataset_dir: Path,
) -> Tuple[Dict[Tuple[str, str], Path], Dict[Tuple[str, str], Path]]:
    """Map ``(split, stem)`` keys to image paths and label paths."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Gecerli YOLO dizini bulunamadi ('images/' ve 'labels/' gerekli): {dataset_dir}"
        )

    images: Dict[Tuple[str, str], Path] = {}
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(images_dir)
            split_key = str(rel.parent).replace("\\", "/")
            images[(split_key, path.stem)] = path

    labels: Dict[Tuple[str, str], Path] = {}
    for path in sorted(labels_dir.rglob("*.txt")):
        if path.is_file():
            rel = path.relative_to(labels_dir)
            split_key = str(rel.parent).replace("\\", "/")
            labels[(split_key, path.stem)] = path

    return images, labels


def audit_dataset_labels(
    dataset_dir: Path,
    class_names: Dict[int, str] | None = None,
) -> LabelAuditReport:
    """Run full structural, image-integrity, and geometric audit on a YOLO dataset."""
    names = class_names or CLASS_NAMES
    images, labels = _collect_image_label_pairs(dataset_dir)

    report = LabelAuditReport(
        dataset_dir=str(dataset_dir.resolve()),
        total_images=len(images),
        total_label_files=len(labels),
        boxes_per_class={name: 0 for name in names.values()},
        images_per_class={name: 0 for name in names.values()},
    )

    for key, img_path in images.items():
        rel_img = str(img_path.relative_to(dataset_dir)).replace("\\", "/")
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width, height = im.size
                if width <= 0 or height <= 0:
                    report.corrupt_images.append(rel_img)
        except (UnidentifiedImageError, OSError):
            report.corrupt_images.append(rel_img)

        if key not in labels:
            report.missing_label_files.append(rel_img)

    for key, lbl_path in labels.items():
        rel_lbl = str(lbl_path.relative_to(dataset_dir)).replace("\\", "/")
        if key not in images:
            report.orphan_label_files.append(rel_lbl)

        boxes, errors, warnings = parse_yolo_label_file(
            lbl_path,
            num_classes=len(names),
            relative_name=rel_lbl,
        )
        if not boxes and not errors:
            report.empty_label_files.append(rel_lbl)

        report.critical_errors.extend(errors)
        report.warnings.extend(warnings)
        report.total_boxes += len(boxes)

        seen_classes: set[int] = set()
        for box in boxes:
            cname = names[box.class_id]
            report.boxes_per_class[cname] += 1
            seen_classes.add(box.class_id)
        for cid in seen_classes:
            report.images_per_class[names[cid]] += 1

    return report


def _class_color(class_id: int) -> Tuple[int, int, int]:
    """Deterministic high-contrast BGR color per class id."""
    palette: Sequence[Tuple[int, int, int]] = (
        (46, 204, 113),   # green
        (52, 152, 219),   # blue
        (241, 196, 15),   # yellow
        (155, 89, 182),   # purple
        (26, 188, 156),   # teal
        (230, 126, 34),   # orange
        (231, 76, 60),    # red (no_helmet)
        (192, 57, 43),    # dark red
        (211, 84, 0),     # burnt orange
        (142, 68, 173),   # dark purple
        (41, 128, 185),   # dark blue
        (220, 20, 60),    # crimson (no_vest)
    )
    return palette[class_id % len(palette)]


def render_label_audit_samples(
    dataset_dir: Path,
    output_dir: Path,
    num_samples: int = 12,
    seed: int = 42,
    class_names: Dict[int, str] | None = None,
) -> List[Path]:
    """Draw labeled bounding boxes onto representative images for visual inspection.

    Never modifies files in ``dataset_dir``; writes annotated copies into ``output_dir``.
    """
    names = class_names or CLASS_NAMES
    images, labels = _collect_image_label_pairs(dataset_dir)
    paired_keys = [k for k in sorted(images.keys()) if k in labels]
    if not paired_keys:
        raise ValueError(f"Gorsel denetim icin eslesmis goruntu/etiket bulunamadi: {dataset_dir}")

    rng = random.Random(seed)
    class_to_keys: Dict[int, List[Tuple[str, str]]] = {cid: [] for cid in names}
    parsed_cache: Dict[Tuple[str, str], List[BoundingBox]] = {}

    for key in paired_keys:
        boxes, _, _ = parse_yolo_label_file(labels[key], num_classes=len(names))
        parsed_cache[key] = boxes
        for cid in {b.class_id for b in boxes}:
            class_to_keys[cid].append(key)

    selected: List[Tuple[str, str]] = []
    selected_set: set[Tuple[str, str]] = set()

    # Try to cover every class at least once for thorough visual auditing.
    for cid in sorted(class_to_keys.keys()):
        candidates = [k for k in class_to_keys[cid] if k not in selected_set]
        if candidates and len(selected) < num_samples:
            choice = rng.choice(candidates)
            selected.append(choice)
            selected_set.add(choice)

    remaining = [k for k in paired_keys if k not in selected_set]
    rng.shuffle(remaining)
    for key in remaining:
        if len(selected) >= num_samples:
            break
        selected.append(key)
        selected_set.add(key)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for idx, key in enumerate(selected, start=1):
        img_path = images[key]
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        img_h, img_w = image.shape[:2]

        for box in parsed_cache[key]:
            x1 = max(0, int(round((box.x_center - box.width / 2.0) * img_w)))
            y1 = max(0, int(round((box.y_center - box.height / 2.0) * img_h)))
            x2 = min(img_w - 1, int(round((box.x_center + box.width / 2.0) * img_w)))
            y2 = min(img_h - 1, int(round((box.y_center + box.height / 2.0) * img_h)))
            color = _class_color(box.class_id)
            label_text = f"{box.class_id}:{names[box.class_id]}"

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            text_y = max(th + 4, y1)
            cv2.rectangle(image, (x1, text_y - th - 4), (x1 + tw + 4, text_y), color, -1)
            cv2.putText(
                image,
                label_text,
                (x1 + 2, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        out_path = output_dir / f"audit_{idx:02d}_{key[0]}_{key[1]}.jpg"
        cv2.imwrite(str(out_path), image)
        saved_paths.append(out_path)

    return saved_paths


def main() -> None:
    """CLI entry point to audit raw dataset labels and render visual samples."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="YOLO etiketlerinin formatini, sinif dagilimini ve kutularini denetler."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_root / "data" / "raw" / DATASET_NAME,
        help="Denetlenecek YOLO veri seti klasoru.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "label_audit",
        help="Rapor ve gorsel denetim ciktilarinin yazilacagi klasor.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=12,
        help="Gozle kontrol icin cizilecek ornek goruntu sayisi.",
    )
    args = parser.parse_args()

    report = audit_dataset_labels(args.dataset_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "label_audit_report.json"

    summary_payload = {
        "dataset_dir": report.dataset_dir,
        "is_clean": report.is_clean,
        "total_images": report.total_images,
        "total_label_files": report.total_label_files,
        "total_boxes": report.total_boxes,
        "corrupt_images_count": len(report.corrupt_images),
        "missing_label_files_count": len(report.missing_label_files),
        "orphan_label_files_count": len(report.orphan_label_files),
        "empty_label_files_count": len(report.empty_label_files),
        "critical_errors_count": len(report.critical_errors),
        "warnings_count": len(report.warnings),
        "warnings_by_type": _count_issues_by_type(report.warnings),
        "boxes_per_class": report.boxes_per_class,
        "images_per_class": report.images_per_class,
        "critical_errors": [asdict(e) for e in report.critical_errors[:50]],
        "sample_warnings": [asdict(w) for w in report.warnings[:20]],
    }
    report_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sample_paths = render_label_audit_samples(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir / "samples",
        num_samples=args.num_samples,
    )
    summary_payload["rendered_audit_samples"] = len(sample_paths)
    summary_payload["samples_dir"] = str((args.output_dir / "samples").resolve())
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False))


def _count_issues_by_type(issues: Sequence[LabelIssue]) -> Dict[str, int]:
    """Group issue counts by ``issue_type``."""
    counts: Dict[str, int] = {}
    for issue in issues:
        counts[issue.issue_type] = counts.get(issue.issue_type, 0) + 1
    return counts


if __name__ == "__main__":
    main()
