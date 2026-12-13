"""Group-based, leakage-free train/val/test splitting for YOLO datasets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import imagehash
import numpy as np
from PIL import Image
import yaml

from yolo_ppe.download_data import CLASS_NAMES, DATASET_NAME, IMAGE_EXTENSIONS
from yolo_ppe.validate_labels import parse_yolo_label_file

DEFAULT_PHASH_THRESHOLD = 10
DEFAULT_DHASH_THRESHOLD = 10
ROBOFLOW_SUFFIX_RE = re.compile(r"\.rf\.[0-9a-fA-F]+$")
MULTI_ANGLE_RE = re.compile(r"^(.+?)[-_](?:angle|view|frame|crop|aug|copy)[-_]?\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageRecord:
    """Metadata and perceptual fingerprints for a single raw image."""

    record_id: str
    original_split: str
    image_path: str
    label_path: str
    sha256: str
    phash_hex: str
    phash_flip_hex: str
    dhash_hex: str
    dhash_flip_hex: str
    filename_group_key: Optional[str]
    class_ids: Tuple[int, ...]


@dataclass(frozen=True)
class LeakageReport:
    """Verification result proving zero overlap across train/val/test splits."""

    is_leak_free: bool
    total_images: int
    counts_by_split: Dict[str, int]
    unique_groups_by_split: Dict[str, int]
    shared_group_ids: List[str]
    shared_sha256: List[str]
    cross_split_near_duplicates: List[Dict[str, object]]
    phash_threshold: int
    dhash_threshold: int


class _UnionFind:
    """Disjoint-set structure for merging duplicate/near-duplicate images into groups."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for exact byte-level duplicate detection."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_filename_group_key(stem: str) -> Optional[str]:
    """Extract an explicit object/source prefix if the filename uses aug/angle patterns."""
    cleaned = ROBOFLOW_SUFFIX_RE.sub("", stem)
    if cleaned != stem:
        return f"rf:{cleaned}"
    match = MULTI_ANGLE_RE.match(stem)
    if match:
        return f"obj:{match.group(1)}"
    return None


def _hash_to_uint64(hex_str: str) -> np.uint64:
    """Convert a 16-char 64-bit hex hash into an unsigned 64-bit integer."""
    return np.uint64(int(hex_str, 16))


def _hamming_distance_matrix(hashes_a: np.ndarray, hashes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise 64-bit Hamming distances between two uint64 arrays."""
    xor = np.bitwise_xor(hashes_a[:, None], hashes_b[None, :])
    # Vectorized popcount via byte lookup table (works on all NumPy versions)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    xor_bytes = xor.view(np.uint8).reshape(xor.shape + (8,))
    return lut[xor_bytes].sum(axis=-1, dtype=np.uint8)


def fingerprint_dataset(raw_dataset_dir: Path, num_classes: int = len(CLASS_NAMES)) -> List[ImageRecord]:
    """Compute SHA-256, pHash, dHash (normal + horizontally flipped), and classes for all images."""
    images_dir = raw_dataset_dir / "images"
    labels_dir = raw_dataset_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Ham veri dizininde 'images/' ve 'labels/' bulunamadi: {raw_dataset_dir}"
        )

    records: List[ImageRecord] = []
    for img_path in sorted(images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = img_path.relative_to(images_dir)
        original_split = rel.parts[0] if len(rel.parts) > 1 else "root"
        lbl_path = (labels_dir / rel).with_suffix(".txt")
        if not lbl_path.exists():
            raise FileNotFoundError(f"Eslesen etiket dosyasi bulunamadi: {lbl_path}")

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            ph = str(imagehash.phash(rgb))
            ph_flip = str(imagehash.phash(flipped))
            dh = str(imagehash.dhash(rgb))
            dh_flip = str(imagehash.dhash(flipped))

        boxes, errors, _ = parse_yolo_label_file(lbl_path, num_classes=num_classes)
        if errors:
            raise ValueError(
                f"Bolme oncesi kritik etiket hatasi tespit edildi ({lbl_path}): {errors[0].detail}"
            )
        class_ids = tuple(sorted({b.class_id for b in boxes}))
        record_id = f"{original_split}__{img_path.stem}"

        records.append(
            ImageRecord(
                record_id=record_id,
                original_split=original_split,
                image_path=str(img_path.resolve()),
                label_path=str(lbl_path.resolve()),
                sha256=_sha256_file(img_path),
                phash_hex=ph,
                phash_flip_hex=ph_flip,
                dhash_hex=dh,
                dhash_flip_hex=dh_flip,
                filename_group_key=_extract_filename_group_key(img_path.stem),
                class_ids=class_ids,
            )
        )

    if not records:
        raise ValueError(f"Hic goruntu bulunamadi: {images_dir}")
    return records


def build_object_groups(
    records: Sequence[ImageRecord],
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Cluster identical, near-duplicate, flipped, or same-prefix images into group IDs."""
    n = len(records)
    uf = _UnionFind(n)
    merge_reasons: Dict[str, int] = {
        "exact_sha256_pairs": 0,
        "filename_prefix_pairs": 0,
        "perceptual_near_duplicate_pairs": 0,
    }

    # 1. Exact byte duplicates (SHA-256)
    sha_first: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        if rec.sha256 in sha_first:
            uf.union(sha_first[rec.sha256], idx)
            merge_reasons["exact_sha256_pairs"] += 1
        else:
            sha_first[rec.sha256] = idx

    # 2. Explicit object/augmentation filename keys
    key_first: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        if rec.filename_group_key is None:
            continue
        if rec.filename_group_key in key_first:
            uf.union(key_first[rec.filename_group_key], idx)
            merge_reasons["filename_prefix_pairs"] += 1
        else:
            key_first[rec.filename_group_key] = idx

    # 3. Perceptual near-duplicates (pHash and dHash, normal + horizontal flip)
    ph = np.array([_hash_to_uint64(r.phash_hex) for r in records], dtype=np.uint64)
    ph_f = np.array([_hash_to_uint64(r.phash_flip_hex) for r in records], dtype=np.uint64)
    dh = np.array([_hash_to_uint64(r.dhash_hex) for r in records], dtype=np.uint64)
    dh_f = np.array([_hash_to_uint64(r.dhash_flip_hex) for r in records], dtype=np.uint64)

    ph_dist = np.minimum(_hamming_distance_matrix(ph, ph), _hamming_distance_matrix(ph, ph_f))
    dh_dist = np.minimum(_hamming_distance_matrix(dh, dh), _hamming_distance_matrix(dh, dh_f))

    # Merge if either pHash or dHash is within threshold
    near_mask = (ph_dist <= phash_threshold) | (dh_dist <= dhash_threshold)
    rows, cols = np.where(np.triu(near_mask, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        uf.union(i, j)
        merge_reasons["perceptual_near_duplicate_pairs"] += 1

    # Assign deterministic readable group IDs
    root_to_gid: Dict[int, str] = {}
    record_to_group: Dict[str, str] = {}
    next_gid = 1
    for idx, rec in enumerate(records):
        root = uf.find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = f"grp_{next_gid:04d}"
            next_gid += 1
        record_to_group[rec.record_id] = root_to_gid[root]

    return record_to_group, merge_reasons


def assign_groups_to_splits(
    records: Sequence[ImageRecord],
    record_to_group: Dict[str, str],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, str]:
    """Assign entire groups to train/val/test while preserving class balance.

    Every image sharing a ``group_id`` is guaranteed to land in the same split.
    """
    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Split oranlarinin toplami 1.0 olmalidir: {ratios}")

    split_names = ("train", "val", "test")
    ratio_map = {"train": train_r, "val": val_r, "test": test_r}

    groups: Dict[str, List[ImageRecord]] = defaultdict(list)
    global_class_counts: Counter[int] = Counter()
    for rec in records:
        gid = record_to_group[rec.record_id]
        groups[gid].append(rec)
        for cid in rec.class_ids:
            global_class_counts[cid] += 1

    total_images = len(records)
    target_counts = {s: total_images * ratio_map[s] for s in split_names}
    target_class_counts = {
        s: {cid: cnt * ratio_map[s] for cid, cnt in global_class_counts.items()}
        for s in split_names
    }

    rng = random.Random(seed)
    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    # Sort larger groups and groups containing rarer classes first for tighter balance
    def _group_priority(gid: str) -> Tuple[int, int]:
        members = groups[gid]
        cids = [cid for m in members for cid in m.class_ids]
        rarest = min((global_class_counts[c] for c in cids), default=total_images + 1)
        return (rarest, -len(members))

    group_ids.sort(key=_group_priority)

    split_image_counts: Dict[str, int] = {s: 0 for s in split_names}
    split_class_counts: Dict[str, Counter[int]] = {s: Counter() for s in split_names}
    group_to_split: Dict[str, str] = {}

    for gid in group_ids:
        members = groups[gid]
        group_size = len(members)
        group_classes = Counter(cid for m in members for cid in m.class_ids)

        best_split = "train"
        best_score = float("inf")
        for s in split_names:
            # Penalize overshooting total image target + class-level targets
            size_after = split_image_counts[s] + group_size
            size_error = (size_after - target_counts[s]) / max(target_counts[s], 1.0)

            class_error = 0.0
            for cid, add_cnt in group_classes.items():
                tgt = max(target_class_counts[s].get(cid, 1.0), 1.0)
                class_error += ((split_class_counts[s][cid] + add_cnt) - tgt) / tgt
            if group_classes:
                class_error /= len(group_classes)

            # Combined greedy balance score (lower is better)
            score = 1.5 * size_error + class_error
            if score < best_score:
                best_score = score
                best_split = s

        group_to_split[gid] = best_split
        split_image_counts[best_split] += group_size
        split_class_counts[best_split].update(group_classes)

    return {rec.record_id: group_to_split[record_to_group[rec.record_id]] for rec in records}


def verify_no_leakage(
    manifest_records: Sequence[Dict[str, object]],
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> LeakageReport:
    """Independently verify zero group, exact-hash, or near-duplicate overlap across splits."""
    counts_by_split: Dict[str, int] = defaultdict(int)
    groups_by_split: Dict[str, set[str]] = defaultdict(set)
    sha_by_split: Dict[str, set[str]] = defaultdict(set)

    for rec in manifest_records:
        s = str(rec["split"])
        counts_by_split[s] += 1
        groups_by_split[s].add(str(rec["group_id"]))
        sha_by_split[s].add(str(rec["sha256"]))

    splits = sorted(counts_by_split.keys())
    shared_groups: set[str] = set()
    shared_shas: set[str] = set()
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            shared_groups.update(groups_by_split[s1] & groups_by_split[s2])
            shared_shas.update(sha_by_split[s1] & sha_by_split[s2])

    # Pairwise cross-split perceptual distance audit
    ph = np.array([_hash_to_uint64(str(r["phash_hex"])) for r in manifest_records], dtype=np.uint64)
    ph_f = np.array([_hash_to_uint64(str(r["phash_flip_hex"])) for r in manifest_records], dtype=np.uint64)
    dh = np.array([_hash_to_uint64(str(r["dhash_hex"])) for r in manifest_records], dtype=np.uint64)
    dh_f = np.array([_hash_to_uint64(str(r["dhash_flip_hex"])) for r in manifest_records], dtype=np.uint64)

    ph_dist = np.minimum(_hamming_distance_matrix(ph, ph), _hamming_distance_matrix(ph, ph_f))
    dh_dist = np.minimum(_hamming_distance_matrix(dh, dh), _hamming_distance_matrix(dh, dh_f))

    near_mask = (ph_dist <= phash_threshold) | (dh_dist <= dhash_threshold)
    rows, cols = np.where(np.triu(near_mask, k=1))

    cross_split_near: List[Dict[str, object]] = []
    for i, j in zip(rows.tolist(), cols.tolist()):
        r1, r2 = manifest_records[i], manifest_records[j]
        if r1["split"] != r2["split"]:
            cross_split_near.append(
                {
                    "record_a": r1["record_id"],
                    "split_a": r1["split"],
                    "record_b": r2["record_id"],
                    "split_b": r2["split"],
                    "phash_dist": int(ph_dist[i, j]),
                    "dhash_dist": int(dh_dist[i, j]),
                }
            )

    is_clean = not shared_groups and not shared_shas and not cross_split_near
    return LeakageReport(
        is_leak_free=is_clean,
        total_images=len(manifest_records),
        counts_by_split=dict(counts_by_split),
        unique_groups_by_split={s: len(g) for s, g in groups_by_split.items()},
        shared_group_ids=sorted(shared_groups),
        shared_sha256=sorted(shared_shas),
        cross_split_near_duplicates=cross_split_near,
        phash_threshold=phash_threshold,
        dhash_threshold=dhash_threshold,
    )


def create_leakage_free_split(
    raw_dataset_dir: Path,
    split_output_dir: Path,
    yaml_output_path: Path,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    seed: int = 42,
) -> Dict[str, object]:
    """Build a leakage-free train/val/test copy in ``split_output_dir`` and write YOLO YAML."""
    records = fingerprint_dataset(raw_dataset_dir)
    record_to_group, merge_reasons = build_object_groups(
        records,
        phash_threshold=phash_threshold,
        dhash_threshold=dhash_threshold,
    )

    # Audit the original raw train/val split for hidden leakage (educational comparison)
    raw_audit_records = [
        {
            "record_id": r.record_id,
            "split": r.original_split,
            "group_id": record_to_group[r.record_id],
            "sha256": r.sha256,
            "phash_hex": r.phash_hex,
            "phash_flip_hex": r.phash_flip_hex,
            "dhash_hex": r.dhash_hex,
            "dhash_flip_hex": r.dhash_flip_hex,
        }
        for r in records
    ]
    raw_leakage = verify_no_leakage(
        raw_audit_records,
        phash_threshold=phash_threshold,
        dhash_threshold=dhash_threshold,
    )

    record_to_split = assign_groups_to_splits(
        records,
        record_to_group=record_to_group,
        ratios=ratios,
        seed=seed,
    )

    # Rebuild clean output directory (never touching raw_dataset_dir!)
    if split_output_dir.exists():
        shutil.rmtree(split_output_dir)
    for split_name in ("train", "val", "test"):
        (split_output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (split_output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    manifest_records: List[Dict[str, object]] = []
    class_presence_by_split: Dict[str, Counter[str]] = {
        s: Counter() for s in ("train", "val", "test")
    }

    for rec in records:
        target_split = record_to_split[rec.record_id]
        src_img = Path(rec.image_path)
        src_lbl = Path(rec.label_path)
        dest_stem = rec.record_id
        dest_img = split_output_dir / "images" / target_split / f"{dest_stem}{src_img.suffix.lower()}"
        dest_lbl = split_output_dir / "labels" / target_split / f"{dest_stem}.txt"

        shutil.copy2(src_img, dest_img)
        shutil.copy2(src_lbl, dest_lbl)

        for cid in rec.class_ids:
            class_presence_by_split[target_split][CLASS_NAMES[cid]] += 1

        manifest_records.append(
            {
                "record_id": rec.record_id,
                "original_split": rec.original_split,
                "split": target_split,
                "group_id": record_to_group[rec.record_id],
                "sha256": rec.sha256,
                "phash_hex": rec.phash_hex,
                "phash_flip_hex": rec.phash_flip_hex,
                "dhash_hex": rec.dhash_hex,
                "dhash_flip_hex": rec.dhash_flip_hex,
                "image_relpath": str(dest_img.relative_to(split_output_dir)).replace("\\", "/"),
                "label_relpath": str(dest_lbl.relative_to(split_output_dir)).replace("\\", "/"),
                "class_ids": list(rec.class_ids),
            }
        )

    new_leakage = verify_no_leakage(
        manifest_records,
        phash_threshold=phash_threshold,
        dhash_threshold=dhash_threshold,
    )
    if not new_leakage.is_leak_free:
        raise RuntimeError(
            "Yeni bolmede beklenmeyen veri sizintisi tespit edildi! "
            f"Ortak gruplar: {new_leakage.shared_group_ids}"
        )

    # Save manifest & YOLO dataset YAML
    group_sizes = Counter(record_to_group.values())
    multi_image_groups = {gid: sz for gid, sz in group_sizes.items() if sz > 1}

    summary = {
        "raw_dataset_dir": str(raw_dataset_dir.resolve()),
        "split_output_dir": str(split_output_dir.resolve()),
        "yaml_path": str(yaml_output_path.resolve()),
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "total_images": len(records),
        "total_unique_groups": len(group_sizes),
        "multi_image_groups_count": len(multi_image_groups),
        "largest_group_size": max(group_sizes.values()),
        "merge_reasons": merge_reasons,
        "raw_original_split_leakage": {
            "is_leak_free": raw_leakage.is_leak_free,
            "shared_group_ids_count": len(raw_leakage.shared_group_ids),
            "shared_sha256_count": len(raw_leakage.shared_sha256),
            "cross_split_near_duplicates_count": len(raw_leakage.cross_split_near_duplicates),
        },
        "new_split_leakage": asdict(new_leakage),
        "images_per_class_by_split": {
            s: dict(sorted(counter.items())) for s, counter in class_presence_by_split.items()
        },
    }

    manifest_path = split_output_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps({"summary": summary, "records": manifest_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    yaml_output_path.parent.mkdir(parents=True, exist_ok=True)
    rel_split_prefix = Path(
        os.path.relpath(split_output_dir.resolve(), start=yaml_output_path.parent.resolve())
    ).as_posix()
    yaml_payload = {
        "train": f"{rel_split_prefix}/images/train",
        "val": f"{rel_split_prefix}/images/val",
        "test": f"{rel_split_prefix}/images/test",
        "names": dict(CLASS_NAMES),
    }
    yaml_output_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI entry point to create and verify a leakage-free train/val/test split."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Grup bazli, veri sizintisiz train/val/test bolmesi olusturur."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "data" / "raw" / DATASET_NAME,
        help="Ham YOLO veri seti dizini.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "split",
        help="Yeni train/val/test cikti dizini.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        default=project_root / "configs" / "dataset.yaml",
        help="Ultralytics dataset.yaml cikti yolu.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = create_leakage_free_split(
        raw_dataset_dir=args.raw_dir,
        split_output_dir=args.output_dir,
        yaml_output_path=args.yaml_path,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
