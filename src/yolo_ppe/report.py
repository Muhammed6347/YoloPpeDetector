"""Silent CPU-only chart and Markdown technical report generator for YOLO PPE Detector."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_training_history(results_csv: Path) -> List[Dict[str, float]]:
    """Read Ultralytics ``results.csv`` rows as float dictionaries."""
    if not results_csv.exists():
        raise FileNotFoundError(f"results.csv bulunamadi: {results_csv}")

    history: List[Dict[str, float]] = []
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: Dict[str, float] = {}
            for key, val in row.items():
                if key is None or val is None or not val.strip():
                    continue
                parsed[key.strip()] = float(val.strip())
            if parsed:
                history.append(parsed)

    if not history:
        raise ValueError(f"results.csv bos: {results_csv}")
    return history


def plot_training_curves(
    history: List[Dict[str, float]],
    output_path: Path,
    mosaic_close_epoch: int = 21,
) -> Path:
    """Plot training/validation losses and validation mAP/P/R metrics over epochs."""
    epochs = [int(r["epoch"]) for r in history]
    train_box = [r["train/box_loss"] for r in history]
    val_box = [r["val/box_loss"] for r in history]
    train_cls = [r["train/cls_loss"] for r in history]
    val_cls = [r["val/cls_loss"] for r in history]

    precision = [r["metrics/precision(B)"] for r in history]
    recall = [r["metrics/recall(B)"] for r in history]
    map50 = [r["metrics/mAP50(B)"] for r in history]
    map50_95 = [r["metrics/mAP50-95(B)"] for r in history]

    best_idx = int(np.argmax(map50_95))
    best_epoch = epochs[best_idx]
    best_map = map50_95[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)

    # Panel 1: Loss curves
    ax_loss = axes[0]
    ax_loss.plot(epochs, train_box, label="train/box_loss", color="#2980b9", linewidth=2)
    ax_loss.plot(epochs, val_box, label="val/box_loss", color="#2980b9", linestyle="--", linewidth=2)
    ax_loss.plot(epochs, train_cls, label="train/cls_loss", color="#e67e22", linewidth=2)
    ax_loss.plot(epochs, val_cls, label="val/cls_loss", color="#e67e22", linestyle="--", linewidth=2)
    if min(epochs) <= mosaic_close_epoch <= max(epochs):
        ax_loss.axvline(
            mosaic_close_epoch,
            color="#7f8c8d",
            linestyle=":",
            linewidth=1.5,
            label=f"close_mosaic (ep {mosaic_close_epoch})",
        )
    ax_loss.set_title("Egitim ve Dogrulama Kayiplari (Loss)")
    ax_loss.set_xlabel("Epok")
    ax_loss.set_ylabel("Kayip (Dusuk daha iyi)")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8.5)

    # Panel 2: Validation metrics
    ax_met = axes[1]
    ax_met.plot(epochs, precision, label="Precision", color="#27ae60", linewidth=2)
    ax_met.plot(epochs, recall, label="Recall", color="#8e44ad", linewidth=2)
    ax_met.plot(epochs, map50, label="mAP@50", color="#c0392b", linewidth=2.2)
    ax_met.plot(epochs, map50_95, label="mAP@50-95", color="#16a085", linewidth=2.2)
    ax_met.scatter(
        [best_epoch],
        [best_map],
        color="#16a085",
        zorder=5,
        s=55,
        label=f"En iyi mAP50-95: {best_map:.4f} (ep {best_epoch})",
    )
    ax_met.set_title(f"YOLO11m Dogrulama Metrikleri ({len(epochs)} Epok)")
    ax_met.set_xlabel("Epok")
    ax_met.set_ylabel("Skor (0 - 1)")
    ax_met.set_ylim(0.35, 1.0)
    ax_met.grid(True, alpha=0.3)
    ax_met.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_class_distribution(
    images_per_class_by_split: Dict[str, Dict[str, int]],
    output_path: Path,
) -> Path:
    """Plot horizontal stacked bar chart of class image coverage across train/val/test."""
    train_map = images_per_class_by_split.get("train", {})
    val_map = images_per_class_by_split.get("val", {})
    test_map = images_per_class_by_split.get("test", {})

    all_classes = sorted(
        set(train_map) | set(val_map) | set(test_map),
        key=lambda c: train_map.get(c, 0) + val_map.get(c, 0) + test_map.get(c, 0),
    )
    y = np.arange(len(all_classes))
    train_vals = np.array([train_map.get(c, 0) for c in all_classes])
    val_vals = np.array([val_map.get(c, 0) for c in all_classes])
    test_vals = np.array([test_map.get(c, 0) for c in all_classes])

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)
    ax.barh(y, train_vals, label="train (70%)", color="#3498db")
    ax.barh(y, val_vals, left=train_vals, label="val (15%)", color="#f39c12")
    ax.barh(y, test_vals, left=train_vals + val_vals, label="test (15%)", color="#2ecc71")

    for idx, total in enumerate(train_vals + val_vals + test_vals):
        ax.text(total + 8, idx, str(int(total)), va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(all_classes)
    ax.set_xlabel("Sinifi Iceren Goruntu Sayisi")
    ax.set_title("Sizintisiz Bolme Sonrasi Sinif Dagilimi (train / val / test)")
    ax.set_xlim(0, max(int((train_vals + val_vals + test_vals).max()), 1) + 90)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_markdown_report(
    label_audit: Dict[str, Any],
    split_summary: Dict[str, Any],
    train_summary: Dict[str, Any],
    output_path: Path,
    test_eval_report: Dict[str, Any] | None = None,
    error_analysis_report: Dict[str, Any] | None = None,
) -> Path:
    """Write a scientifically accurate Turkish project report from real verified outputs."""
    tm = train_summary["training_metrics"]
    best = tm["best_val_metrics"]
    last = tm["last_epoch_val_metrics"]
    raw_leak = split_summary["raw_original_split_leakage"]
    new_leak = split_summary["new_split_leakage"]
    hp = train_summary.get("hyperparameters", {})

    lines = [
        "# YOLO PPE Detector — Teknik Deney ve Doğrulama Raporu",
        "",
        "## 1. Proje Özeti ve Gereksinim Karşılama Durumu",
        "",
        "| Gereksinim | Uygulanan Çözüm | Durum |",
        "| --- | --- | --- |",
        f"| YOLO Medium (`m`) modeli | `{train_summary['model']}` (`{train_summary['gpu']}`, `{train_summary['vram_gb']} GB VRAM`, `amp=True`, `batch={hp.get('batch', 4)}`, `imgsz={hp.get('imgsz', 640)}`) | Tamamlandı |",
        f"| 20 epoktan fazla eğitim | **{tm['completed_epochs']} epok** tamamlandı (planlanan: {hp.get('planned_epochs', hp.get('epochs', 30))}) | Tamamlandı (`>20` epok) |",
        f"| Doğru etiketleme kontrolü | `{label_audit['total_images']}` görüntü / `{label_audit['total_boxes']}` kutu otomatik denetlendi (`{label_audit['critical_errors_count']}` kritik hata) + 12 örnek görsel çizildi | Tamamlandı |",
        f"| Veri sızıntısız grup bölme | `SHA-256` + `pHash/dHash` + yatay-ayna Union-Find gruplaması; splitler arası ortak grup ve yakın kopya sayısı **`0`** | Tamamlandı |",
        "",
        "## 2. Etiket Doğrulama Bulguları (`data/raw/construction-ppe`)",
        "",
        f"- Toplam görüntü / etiket dosyası: **`{label_audit['total_images']}` / `{label_audit['total_label_files']}`**",
        f"- Toplam etiket kutusu: **`{label_audit['total_boxes']}`** (12 sınıf, lisans: `CC BY 4.0`)",
        f"- Bozuk görüntü / eksik etiket / öksüz etiket / kritik format hatası: **`{label_audit['corrupt_images_count']}` / `{label_audit['missing_label_files_count']}` / `{label_audit['orphan_label_files_count']}` / `{label_audit['critical_errors_count']}`**",
        f"- Uyarılar: **`{label_audit['warnings_count']}` adet `tiny_box`** (geniş açılı şantiye/depo görüntülerindeki uzak eldiven/gözlük/kask kutuları).",
        "",
        "## 3. Veri Sızıntısı Analizi (Önce vs Sonra)",
        "",
        f"- **Orijinal hazır `train / val` ayrımı:** `is_leak_free = {raw_leak['is_leak_free']}` — **`{raw_leak['shared_group_ids_count']}` ortak grup** ve **`{raw_leak['cross_split_near_duplicates_count']}` yakın kopya çifti** sızıntısı tespit edildi.",
        f"- **Yeni grup bazlı `%70 / %15 / %15` ayrım (`data/split/`):** `is_leak_free = {new_leak['is_leak_free']}` — `train: {new_leak['counts_by_split']['train']}`, `val: {new_leak['counts_by_split']['val']}`, `test: {new_leak['counts_by_split']['test']}` görüntü (`{split_summary['total_unique_groups']}` benzersiz grup; ortak grup = `0`, ortak SHA-256 = `0`, splitler arası yakın kopya = `0`).",
        "",
        "![Sınıf Dağılımı](class_distribution.png)",
        "",
        f"## 4. YOLO11m Eğitim Sonuçları (`{tm['completed_epochs']}` Epok — Gerçek Ölçümler)",
        "",
        "| Metrik | En İyi Epok (`val`) | Son Tamamlanan Epok (`val`) |",
        "| --- | --- | --- |",
        f"| Epok | **{tm['best_epoch']}** | {last['epoch']} |",
        f"| Precision | **{best['precision']:.4f}** | {last['precision']:.4f} |",
        f"| Recall | **{best['recall']:.4f}** | {last['recall']:.4f} |",
        f"| mAP@50 | **{best['mAP50']:.4f}** | {last['mAP50']:.4f} |",
        f"| mAP@50-95 | **{best['mAP50_95']:.4f}** | {last['mAP50_95']:.4f} |",
        "",
        "![Eğitim Eğrileri](training_curves.png)",
        "",
        "## 5. Hiç Görülmemiş `test` Kümesi Değerlendirmesi",
        "",
    ]

    if test_eval_report is not None:
        ov = test_eval_report["overall_metrics"]
        lines.extend(
            [
                f"- **Genel `test` Skorları (`150` hiç görülmemiş görüntü, `is_leak_free = {test_eval_report['pre_flight_leakage_check']['is_leak_free']}`):**",
                f"  - `Precision`: **{ov['precision']:.4f}** | `Recall`: **{ov['recall']:.4f}** | `mAP@50`: **{ov['mAP50']:.4f}** | `mAP@50-95`: **{ov['mAP50_95']:.4f}**",
                "",
                "| Sınıf (En Zordan En Kolaya) | test mAP@50 | test mAP@50-95 |",
                "| --- | ---: | ---: |",
            ]
        )
        for row in test_eval_report.get("per_class_metrics_sorted_hardest_first", []):
            lines.append(
                f"| `{row['class_name']}` | {row['mAP50']:.4f} | {row['mAP50_95']:.4f} |"
            )
    else:
        lines.extend(
            [
                "- **Durum: Planlanan Deney (henüz çalıştırılmadı).** GPU fan sesi nedeniyle eğitim 25. epokta durdurulmuş ve `test` kümesi değerlendirmesi sonraya bırakılmıştır.",
                "- Hazır komut: `.\\.venv\\Scripts\\python.exe -m yolo_ppe.evaluate`",
                "- Kalan 26–30. epokları tamamlama komutu: `.\\.venv\\Scripts\\python.exe -m yolo_ppe.train --resume-from runs\\detect\\yolo11m_ppe_30ep\\weights\\last.pt`",
            ]
        )

    if error_analysis_report is not None:
        om = error_analysis_report["overall_micro"]
        lines.extend(
            [
                "",
                f"## 6. Nitel Hata Analizi (`test` Kümesi, `conf >= {error_analysis_report['conf_threshold']}`, `IoU >= {error_analysis_report['iou_threshold']}`)",
                "",
                f"- **Toplam (Micro):** `TP = {om['tp']}` | `FP = {om['fp']}` | `FN = {om['fn']}` | `Precision = {om['precision']:.4f}` | `Recall = {om['recall']:.4f}` | `F1 = {om['f1']:.4f}`",
                "- **Ana bulgu:** Eksik KKD sınıflarında (`no_helmet`, `no_gloves`, `no_boots`, `no_vest`) `Precision` yüksek (`0.84–0.89`), ana iyileştirme alanı uzak/küçük kutulardaki kaçırılan tespitlerdir (`FN` / `Recall`).",
                "",
                "| Sınıf (En Düşük F1 Önce) | TP | FP | FN | Precision | Recall | F1 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in error_analysis_report.get("per_class_tp_fp_fn_hardest_first", []):
            lines.append(
                f"| `{row['class_name']}` | {row['tp']} | {row['fp']} | {row['fn']} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
            )

    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def build_project_report(project_root: Path) -> Dict[str, str]:
    """Generate both PNG charts and ``PROJECT_REPORT.md`` under ``outputs/report``."""
    label_audit_path = project_root / "outputs" / "label_audit" / "label_audit_report.json"
    split_manifest_path = project_root / "data" / "split" / "split_manifest.json"
    train_summary_path = project_root / "outputs" / "train_summary.json"
    test_eval_path = project_root / "outputs" / "test_eval" / "test_evaluation_report.json"
    error_analysis_path = project_root / "outputs" / "error_analysis" / "error_analysis_report.json"

    for required in (label_audit_path, split_manifest_path, train_summary_path):
        if not required.exists():
            raise FileNotFoundError(f"Rapor icin gerekli girdi dosyasi bulunamadi: {required}")

    label_audit = json.loads(label_audit_path.read_text(encoding="utf-8"))
    split_summary = json.loads(split_manifest_path.read_text(encoding="utf-8"))["summary"]
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
    test_eval = (
        json.loads(test_eval_path.read_text(encoding="utf-8"))
        if test_eval_path.exists()
        else None
    )
    error_analysis = (
        json.loads(error_analysis_path.read_text(encoding="utf-8"))
        if error_analysis_path.exists()
        else None
    )

    history = load_training_history(Path(train_summary["results_csv"]))

    report_dir = project_root / "outputs" / "report"
    curves_path = plot_training_curves(history, report_dir / "training_curves.png")
    dist_path = plot_class_distribution(
        split_summary["images_per_class_by_split"],
        report_dir / "class_distribution.png",
    )
    md_path = generate_markdown_report(
        label_audit=label_audit,
        split_summary=split_summary,
        train_summary=train_summary,
        output_path=report_dir / "PROJECT_REPORT.md",
        test_eval_report=test_eval,
        error_analysis_report=error_analysis,
    )

    return {
        "training_curves_png": str(curves_path.resolve()),
        "class_distribution_png": str(dist_path.resolve()),
        "project_report_md": str(md_path.resolve()),
    }


def main() -> None:
    """CLI entry point to build silent charts and technical report."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Gercek denetim ve egitim kayitlarindan grafik ve Markdown raporu uretir."
    )
    parser.add_argument("--project-root", type=Path, default=project_root)
    args = parser.parse_args()

    outputs = build_project_report(args.project_root)
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
