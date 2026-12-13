# YOLO PPE Detector (Şantiye İş Güvenliği / KKD Tespiti)

Bu bağımsız Python projesi, açık lisanslı (**CC BY 4.0**) `construction-ppe` veri seti üzerinde aşağıdaki dört temel mühendislik gereksinimini uçtan uca uygular:

1. **YOLO Medium (`m`) modeli:** `yolo11m.pt` (RTX 3050 4 GB VRAM için `amp=True`, `imgsz=640`, `batch=4`, `workers=2`).
2. **20 epoktan fazla eğitim:** `epochs=30` planı (ilk koşuda **25 epok** tamamlandı ve `best.pt` / `last.pt` kaydedildi; istenirse kalan 5 epok `--resume-from` ile devam ettirilebilir).
3. **Doğru etiketleme denetimi:** `validate_labels.py` ile 1.000 görüntü ve 14.863 kutuda yapısal/geometrik kontrol + görsel kutu denetimi.
4. **Veri sızıntısız grup bazlı bölme:** `split_dataset.py` ile `SHA-256`, `pHash`/`dHash` ve yatay-ayna kontrolüyle aynı nesne/sahne grupları bölünmeden `%70 / %15 / %15` (`700 / 150 / 150`) ayrım ve sıfır sızıntı `pytest` kanıtı.

## Kurulum (Adım 1)

```powershell
cd C:\Projects\YoloPpeDetector
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
```

## Çalıştırma Adımları

### 1. Ortam ve GPU Doğrulaması
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.env_check
```

### 2. Ham Veri Setini İndirme (`data/raw/`)
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.download_data
```

### 3. Otomatik ve Görsel Etiket Denetimi (`outputs/label_audit/`)
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.validate_labels
```

### 4. Grup Bazlı Veri Sızıntısız Bölme (`data/split/` ve `configs/dataset.yaml`)
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.split_dataset
```

### 5. YOLO11m Eğitimi (`>20` Epok)
Sıfırdan 30 epok başlatmak için:
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.train --model yolo11m.pt --epochs 30 --imgsz 640 --batch 4 --workers 2 --patience 30
```

25. epokta durdurulan eğitime `last.pt` üzerinden kalan 5 epok için devam etmek istersen:
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.train --resume-from runs\detect\yolo11m_ppe_30ep\weights\last.pt
```

### 6. Hiç Görülmemiş `test` Kümesi Değerlendirmesi ve Tek Görüntü Tahmini
Tüm `150` test görüntüsünde sınıf bazlı değerlendirme ve örnek tahmin görselleri üretmek için:
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.evaluate
```

Tek bir görüntüde sessizce (CPU ile bile) hızlı tahmin yapmak için:
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.evaluate --image data\split\images\test\<goruntu.jpg> --device cpu
```

### 7. Ground-Truth vs. Tahmin Hata Analizi (`TP / FP / FN`)
```powershell
.\.venv\Scripts\python.exe -m yolo_ppe.error_analysis
.\.venv\Scripts\python.exe -m yolo_ppe.report
```

### 8. İnteraktif Streamlit Web Demosu (Fotoğraf Yükle + KKD İhlal Uyarısı)
```powershell
.\.venv\Scripts\streamlit.exe run src\yolo_ppe\app.py
```

## Otomatik Testler
```powershell
.\.venv\Scripts\pytest.exe -v
```
