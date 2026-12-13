"""Download and inspect the open-license Construction-PPE YOLO dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict
import zipfile

import requests

DATASET_NAME = "construction-ppe"
DATASET_LICENSE = "CC BY 4.0"
DATASET_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
    "construction-ppe.zip"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES: Dict[int, str] = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest",
}


@dataclass(frozen=True)
class RawDatasetSummary:
    """Summary statistics of the downloaded raw dataset."""

    dataset_name: str
    license: str
    root_dir: str
    total_images: int
    total_labels: int
    images_by_split: Dict[str, int]
    labels_by_split: Dict[str, int]
    num_classes: int
    class_names: Dict[int, str]


def _default_raw_dir() -> Path:
    """Resolve the project's default ``data/raw`` directory."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "data" / "raw"


def _safe_extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a zip archive while guarding against path traversal (ZipSlip)."""
    target_root = extract_to.resolve()
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = (target_root / member.filename).resolve()
            if not str(member_path).startswith(str(target_root)):
                raise ValueError(
                    f"Guvenli olmayan arsiv yolu tespit edildi: {member.filename}"
                )
        archive.extractall(target_root)


def _count_files_by_split(base_dir: Path, extensions: set[str]) -> Dict[str, int]:
    """Count files grouped by their immediate subdirectory name under ``base_dir``."""
    counts: Dict[str, int] = {}
    if not base_dir.exists():
        return counts
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        rel = path.relative_to(base_dir)
        split_name = rel.parts[0] if len(rel.parts) > 1 else "root"
        counts[split_name] = counts.get(split_name, 0) + 1
    return counts


def inspect_raw_dataset(dataset_dir: Path) -> RawDatasetSummary:
    """Inspect an extracted YOLO dataset directory and return file counts."""
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Ham veri seti klasoru bulunamadi: {dataset_dir}. "
            "Once download_data modulunu calistirin."
        )

    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Beklenen 'images/' ve 'labels/' klasorleri bulunamadi: {dataset_dir}"
        )

    images_by_split = _count_files_by_split(images_dir, IMAGE_EXTENSIONS)
    labels_by_split = _count_files_by_split(labels_dir, {".txt"})

    return RawDatasetSummary(
        dataset_name=DATASET_NAME,
        license=DATASET_LICENSE,
        root_dir=str(dataset_dir.resolve()),
        total_images=sum(images_by_split.values()),
        total_labels=sum(labels_by_split.values()),
        images_by_split=images_by_split,
        labels_by_split=labels_by_split,
        num_classes=len(CLASS_NAMES),
        class_names=dict(CLASS_NAMES),
    )


def download_construction_ppe(
    raw_dir: Path | None = None,
    force: bool = False,
    timeout_seconds: int = 120,
) -> Path:
    """Download and extract Construction-PPE into ``raw_dir/construction-ppe``.

    Existing raw data is preserved unless ``force=True`` is explicitly passed.
    """
    base_raw_dir = (raw_dir or _default_raw_dir()).resolve()
    base_raw_dir.mkdir(parents=True, exist_ok=True)
    target_dir = base_raw_dir / DATASET_NAME

    if target_dir.exists() and not force:
        images_dir = target_dir / "images"
        if images_dir.exists() and any(images_dir.rglob("*.*")):
            return target_dir

    zip_path = base_raw_dir / f"{DATASET_NAME}.zip"
    response = requests.get(DATASET_URL, stream=True, timeout=timeout_seconds)
    response.raise_for_status()

    with zip_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if chunk:
                handle.write(chunk)

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            top_levels = {
                Path(info.filename).parts[0]
                for info in archive.infolist()
                if info.filename and not info.filename.startswith("__MACOSX")
            }
        extract_dest = base_raw_dir if DATASET_NAME in top_levels else target_dir
        extract_dest.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(zip_path, extract_dest)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not (target_dir / "images").exists():
        raise RuntimeError(
            f"Arsiv acildi ancak beklenen klasor yapisi olusmadi: {target_dir}"
        )

    summary = inspect_raw_dataset(target_dir)
    manifest_path = target_dir / "raw_manifest.json"
    manifest_path.write_text(
        json.dumps(asdict(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target_dir


def main() -> None:
    """CLI entry point to download and inspect the raw dataset."""
    parser = argparse.ArgumentParser(
        description="Construction-PPE (CC BY 4.0) veri setini data/raw altina indirir."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Ham veri hedef klasoru (varsayilan: proje_koku/data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut ham veri uzerine yeniden indirme yap.",
    )
    args = parser.parse_args()

    dataset_dir = download_construction_ppe(raw_dir=args.raw_dir, force=args.force)
    summary = inspect_raw_dataset(dataset_dir)
    print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
