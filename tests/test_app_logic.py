"""Silent unit tests for the Streamlit PPE safety-compliance logic."""

from __future__ import annotations

from yolo_ppe.app import summarize_safety_compliance


def test_summarize_safety_compliance_detects_violations() -> None:
    """Missing PPE classes trigger IHLAL_TESPIT_EDILDI with Turkish alert messages."""
    detections = [
        {"class_name": "Person", "confidence": 0.95},
        {"class_name": "vest", "confidence": 0.92},
        {"class_name": "no_helmet", "confidence": 0.81},
        {"class_name": "no_boots", "confidence": 0.88},
        {"class_name": "no_boots", "confidence": 0.84},
    ]
    summary = summarize_safety_compliance(detections)
    assert summary.status == "IHLAL_TESPIT_EDILDI"
    assert summary.total_detections == 5
    assert summary.present_ppe_counts == {"vest": 1}
    assert summary.violation_counts == {"no_boots": 2, "no_helmet": 1}
    assert summary.scene_counts == {"Person": 1}
    assert any("Baret" in msg for msg in summary.violation_alerts)
    assert any("botu eksik (2 adet)" in msg for msg in summary.violation_alerts)


def test_summarize_safety_compliance_ok_when_no_violations() -> None:
    """Compliant worker detections return UYGUN with zero alerts."""
    detections = [
        {"class_name": "Person", "confidence": 0.96},
        {"class_name": "helmet", "confidence": 0.94},
        {"class_name": "vest", "confidence": 0.91},
    ]
    summary = summarize_safety_compliance(detections)
    assert summary.status == "UYGUN"
    assert summary.violation_alerts == []


def test_summarize_safety_compliance_empty() -> None:
    """Empty detections return NESNE_BULUNAMADI cleanly."""
    summary = summarize_safety_compliance([])
    assert summary.status == "NESNE_BULUNAMADI"
    assert summary.total_detections == 0
