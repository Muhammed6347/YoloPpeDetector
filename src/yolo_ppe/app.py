"""Interactive Streamlit web demo and safety-compliance logic for YOLO11m PPE Detector."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image

from yolo_ppe.download_data import CLASS_NAMES, IMAGE_EXTENSIONS

PRESENT_PPE_CLASSES = {"helmet", "gloves", "vest", "boots", "goggles"}
VIOLATION_PPE_CLASSES = {"no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"}
SCENE_CLASSES = {"Person", "forklift"}

VIOLATION_MESSAGES_TR: Dict[str, str] = {
    "no_helmet": "Baret (kask) eksik",
    "no_goggle": "Koruyucu gozluk eksik",
    "no_gloves": "Is eldiveni eksik",
    "no_boots": "Is guvenligi botu eksik",
    "no_vest": "Reflektorlu yelek eksik",
}


@dataclass(frozen=True)
class SafetyComplianceSummary:
    """Structured PPE compliance decision derived from YOLO detections."""

    status: str
    total_detections: int
    present_ppe_counts: Dict[str, int]
    violation_counts: Dict[str, int]
    scene_counts: Dict[str, int]
    violation_alerts: List[str]


def summarize_safety_compliance(
    detections: Sequence[Dict[str, Any]],
) -> SafetyComplianceSummary:
    """Aggregate raw detection records into PPE compliance counts and alerts."""
    present: Counter[str] = Counter()
    violations: Counter[str] = Counter()
    scene: Counter[str] = Counter()

    for det in detections:
        cname = str(det.get("class_name", ""))
        if cname in PRESENT_PPE_CLASSES:
            present[cname] += 1
        elif cname in VIOLATION_PPE_CLASSES:
            violations[cname] += 1
        elif cname in SCENE_CLASSES:
            scene[cname] += 1

    alerts = [
        f"{VIOLATION_MESSAGES_TR[k]} ({cnt} adet)"
        for k, cnt in sorted(violations.items())
    ]

    if violations:
        status = "IHLAL_TESPIT_EDILDI"
    elif present or scene:
        status = "UYGUN"
    else:
        status = "NESNE_BULUNAMADI"

    return SafetyComplianceSummary(
        status=status,
        total_detections=len(detections),
        present_ppe_counts=dict(sorted(present.items())),
        violation_counts=dict(sorted(violations.items())),
        scene_counts=dict(sorted(scene.items())),
        violation_alerts=alerts,
    )


def _load_model_cached(weights_path: str):
    """Cache YOLO model in Streamlit memory to avoid reloading per click."""
    import streamlit as st
    from ultralytics import YOLO

    @st.cache_resource(show_spinner="YOLO11m agirliklari yukleniyor...")
    def _cached(path: str):
        return YOLO(path)

    return _cached(weights_path)


def run_streamlit_app() -> None:
    """Launch the interactive Streamlit PPE inspection demo."""
    import streamlit as st
    import torch

    project_root = Path(__file__).resolve().parents[2]
    default_weights = (
        project_root / "runs" / "detect" / "yolo11m_ppe_30ep" / "weights" / "best.pt"
    )
    test_images_dir = project_root / "data" / "split" / "images" / "test"

    st.set_page_config(
        page_title="YOLO11m KKD (PPE) Guvenlik Analizi",
        layout="wide",
    )
    st.title("Santiye Is Guvenligi — YOLO11m KKD (PPE) Tespiti")
    st.caption(
        "30 epok egitilmis, veri sizintisiz test edilmis YOLO11m modeli (test mAP@50 = 0.801)."
    )

    with st.sidebar:
        st.header("Ayarlar")
        weights_str = st.text_input("Model agirlik yolu (.pt)", value=str(default_weights))
        conf_threshold = st.slider("Guven esigi (confidence)", 0.10, 0.90, 0.30, 0.05)
        device_options = ["cpu"] + (["0 (RTX GPU)"] if torch.cuda.is_available() else [])
        selected_device = st.selectbox("Calisma cihazi", device_options, index=0)
        device_arg: str | int = 0 if selected_device.startswith("0") else "cpu"

    weights_path = Path(weights_str)
    if not weights_path.exists():
        st.error(f"Agirlik dosyasi bulunamadi: {weights_path}")
        st.stop()

    source_mode = st.radio(
        "Goruntu kaynagi",
        ["Bilgisayardan fotograf yukle", "Hic gorulmemis test ornegi sec"],
        horizontal=True,
    )

    pil_image: Image.Image | None = None
    if source_mode == "Bilgisayardan fotograf yukle":
        uploaded = st.file_uploader(
            "Bir santiye/isci fotografi secin (JPG/PNG)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            pil_image = Image.open(uploaded).convert("RGB")
    else:
        if test_images_dir.exists():
            sample_files = sorted(
                p for p in test_images_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )[:25]
            if sample_files:
                chosen = st.selectbox(
                    "Test goruntusu",
                    sample_files,
                    format_func=lambda p: p.name,
                )
                pil_image = Image.open(chosen).convert("RGB")
        else:
            st.warning(f"Test klasoru bulunamadi: {test_images_dir}")

    if pil_image is None:
        st.info("Analiz icin yukaridan bir goruntu yukleyin veya test ornegi secin.")
        return

    model = _load_model_cached(str(weights_path))
    with st.spinner("YOLO11m tahmin yapiyor..."):
        results = model.predict(
            source=pil_image,
            imgsz=640,
            conf=conf_threshold,
            device=device_arg,
            verbose=False,
        )

    res = results[0]
    annotated_bgr = res.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]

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

    summary = summarize_safety_compliance(detections)

    if summary.status == "IHLAL_TESPIT_EDILDI":
        st.error("Guvenlik Ihlali Tespit Edildi: " + " | ".join(summary.violation_alerts))
    elif summary.status == "UYGUN":
        st.success("Eksik KKD ihlali tespit edilmedi (secilen guven esiginde).")
    else:
        st.warning("Bu guven esiginde nesne tespit edilmedi.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Orijinal Goruntu")
        st.image(pil_image, use_container_width=True)
    with col2:
        st.subheader(f"YOLO11m Tahmini ({summary.total_detections} tespit)")
        st.image(np.asarray(annotated_rgb), use_container_width=True)

    st.subheader("KKD Ozet Raporu")
    st.json(asdict(summary))
    if detections:
        st.subheader("Tespit Listesi")
        st.dataframe(detections, use_container_width=True)


if __name__ == "__main__":
    run_streamlit_app()
