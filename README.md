# YOLO11m Construction PPE Detector (Şantiye İş Güvenliği / KKD Tespiti)

[![CI](https://github.com/Muhammed6347/YoloPpeDetector/actions/workflows/ci.yml/badge.svg)](https://github.com/Muhammed6347/YoloPpeDetector/actions/workflows/ci.yml)

Şantiye ve depo ortamlarında **Kişisel Koruyucu Donanım (KKD / PPE)** tespiti (`12` sınıf: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `forklift` ve eksik ekipman sınıfları `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `no_vest`) için uçtan uca mühendislik hattı.

---

## Temel Mühendislik Kriterleri ve Doğrulama Özeti

| Kriter | Uygulanan Yöntem | Doğrulanan Sonuç |
| --- | --- | --- |
| **YOLO Medium (`m`)** | `yolo11m.pt` (20,06M parametre, RTX 3050 4 GB VRAM, `amp=True`, `batch=4`, `imgsz=640`) | VRAM `2,38 / 4,0 GB`, hız `~12,5–19,6 ms/görüntü` |
| **>20 Epok Eğitim** | `epochs=30`, `patience=30`, `close_mosaic=10`, `seed=42` | 30/30 epok tamamlandı (`best_epoch = 30`) |
| **Etiket Doğrulama** | `validate_labels.py`: yapısal/geometrik tarama + 12 örnek görsel kutu denetimi | `1.000` görüntü / `14.863` kutu, **`0` kritik hata** |
| **Veri Sızıntısı = 0** | `split_dataset.py`: `SHA-256` + `pHash/dHash` + yatay-ayna Union-Find gruplama | Ham splitteki **5 ortak grup (8 yakın kopya)** yakalandı → yeni `%70/%15/%15` bölmede **`0` sızıntı** |
| **Test & Hata Analizi** | Hiç görülmemiş `150` `test` görüntüsü (`evaluate.py`, `error_analysis.py`, `threshold_tuning.py`) | `test mAP@50: 0.8006`, `mAP@50-95: 0.5986`, `val`-seçili `conf=0.35` ile `test F1: 0.8539` |

---

## Gerçek Ölçüm Sonuçları (`yolo11m.pt`, 30 Epok)

| Küme | Görüntü / Nesne | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `val` (30. epok) | `150` / `2.312` | `0.8961` | `0.7620` | `0.8140` | `0.6054` |
| **`test` (hiç görülmemiş)** | **`150` / `2.149`** | **`0.8687`** | **`0.7466`** | **`0.8006`** | **`0.5986`** |

- **Güven eşiği optimizasyonu (sızıntısız):** `val` kümesinde `conf=0.35` seçildi (`val F1: 0.8654`). Hiç görülmemiş `test` kümesinde doğrulandığında `conf=0.25` → `conf=0.35` geçişiyle `test F1` **`0.8480` → `0.8539`** yükseldi ve yanlış alarmlar (`FP`) **`216` → `142`** (%34,3 azalış) düştü (`test Precision: 0.9232`).
- **Ayrıntılı teknik rapor:** [outputs/report/PROJECT_REPORT.md](outputs/report/PROJECT_REPORT.md)

### Eğitim Eğrileri (`30` Epok)
![Eğitim Eğrileri](outputs/report/training_curves.png)

### Sızıntısız Bölme Sonrası Sınıf Dağılımı (`700 / 150 / 150`)
![Sınıf Dağılımı](outputs/report/class_distribution.png)

### Doğrulama (`val`) Güven Eşiği Optimizasyonu
![Güven Eşiği Eğrisi](outputs/report/threshold_curve.png)

---

## Kurulum

```powershell
cd C:\Projects\YoloPpeDetector
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
```

## Çalıştırma Hattı

```powershell
# 1. Ortam ve GPU doğrulaması
.\.venv\Scripts\python.exe -m yolo_ppe.env_check

# 2. Açık lisanslı (CC BY 4.0) ham veri setini data/raw/ altına indirme
.\.venv\Scripts\python.exe -m yolo_ppe.download_data

# 3. Otomatik + görsel etiket doğrulaması
.\.venv\Scripts\python.exe -m yolo_ppe.validate_labels

# 4. Grup bazlı, veri sızıntısız %70/%15/%15 bölme ve taşınabilir configs/dataset.yaml üretimi
.\.venv\Scripts\python.exe -m yolo_ppe.split_dataset

# 5. YOLO11m 30 epok eğitim (veya last.pt üzerinden --resume-from ile devam)
.\.venv\Scripts\python.exe -m yolo_ppe.train --model yolo11m.pt --epochs 30 --imgsz 640 --batch 4 --workers 2 --patience 30

# 6. Hiç görülmemiş test kümesi değerlendirmesi ve tek görüntü tahmini
.\.venv\Scripts\python.exe -m yolo_ppe.evaluate
.\.venv\Scripts\python.exe -m yolo_ppe.evaluate --image data\split\images\test\<goruntu.jpg> --device cpu --conf 0.35

# 7. TP/FP/FN hata analizi, güven eşiği optimizasyonu ve teknik rapor üretimi
.\.venv\Scripts\python.exe -m yolo_ppe.error_analysis
.\.venv\Scripts\python.exe -m yolo_ppe.threshold_tuning
.\.venv\Scripts\python.exe -m yolo_ppe.report

# 8. İnteraktif Streamlit KKD web demosu
.\.venv\Scripts\streamlit.exe run src\yolo_ppe\app.py
```

## Otomatik Testler

```powershell
# Yerel tüm kabul ve birim testleri (37 test)
.\.venv\Scripts\pytest.exe -v

# GitHub Actions CI ile birebir aynı saf birim testleri (veri/GPU gerektirmez)
.\.venv\Scripts\pytest.exe -v -m "not local_data"
```
