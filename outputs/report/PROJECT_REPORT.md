# YOLO PPE Detector — Teknik Deney ve Doğrulama Raporu

## 1. Proje Özeti ve Gereksinim Karşılama Durumu

| Gereksinim | Uygulanan Çözüm | Durum |
| --- | --- | --- |
| YOLO Medium (`m`) modeli | `yolo11m.pt` (`NVIDIA GeForce RTX 3050 Laptop GPU`, `4.0 GB VRAM`, `amp=True`, `batch=4`, `imgsz=640`) | Tamamlandı |
| 20 epoktan fazla eğitim | **30 epok** tamamlandı (planlanan: 30) | Tamamlandı (`>20` epok) |
| Doğru etiketleme kontrolü | `1000` görüntü / `14863` kutu otomatik denetlendi (`0` kritik hata) + 12 örnek görsel çizildi | Tamamlandı |
| Veri sızıntısız grup bölme | `SHA-256` + `pHash/dHash` + yatay-ayna Union-Find gruplaması; splitler arası ortak grup ve yakın kopya sayısı **`0`** | Tamamlandı |

## 2. Etiket Doğrulama Bulguları (`data/raw/construction-ppe`)

- Toplam görüntü / etiket dosyası: **`1000` / `1000`**
- Toplam etiket kutusu: **`14863`** (12 sınıf, lisans: `CC BY 4.0`)
- Bozuk görüntü / eksik etiket / öksüz etiket / kritik format hatası: **`0` / `0` / `0` / `0`**
- Uyarılar: **`2883` adet `tiny_box`** (geniş açılı şantiye/depo görüntülerindeki uzak eldiven/gözlük/kask kutuları).

## 3. Veri Sızıntısı Analizi (Önce vs Sonra)

- **Orijinal hazır `train / val` ayrımı:** `is_leak_free = False` — **`5` ortak grup** ve **`8` yakın kopya çifti** sızıntısı tespit edildi.
- **Yeni grup bazlı `%70 / %15 / %15` ayrım (`data/split/`):** `is_leak_free = True` — `train: 700`, `val: 150`, `test: 150` görüntü (`978` benzersiz grup; ortak grup = `0`, ortak SHA-256 = `0`, splitler arası yakın kopya = `0`).

![Sınıf Dağılımı](class_distribution.png)

## 4. YOLO11m Eğitim Sonuçları (`30` Epok — Gerçek Ölçümler)

| Metrik | En İyi Epok (`val`) | Son Tamamlanan Epok (`val`) |
| --- | --- | --- |
| Epok | **30** | 30 |
| Precision | **0.8961** | 0.8961 |
| Recall | **0.7620** | 0.7620 |
| mAP@50 | **0.8140** | 0.8140 |
| mAP@50-95 | **0.6054** | 0.6054 |

![Eğitim Eğrileri](training_curves.png)

## 5. Hiç Görülmemiş `test` Kümesi Değerlendirmesi

- **Genel `test` Skorları (`150` hiç görülmemiş görüntü, `is_leak_free = True`):**
  - `Precision`: **0.8687** | `Recall`: **0.7466** | `mAP@50`: **0.8006** | `mAP@50-95`: **0.5986**

| Sınıf (En Zordan En Kolaya) | test mAP@50 | test mAP@50-95 |
| --- | ---: | ---: |
| `no_goggle` | 0.4010 | 0.1206 |
| `no_helmet` | 0.6592 | 0.4184 |
| `no_gloves` | 0.7159 | 0.4539 |
| `no_vest` | 0.7263 | 0.4971 |
| `no_boots` | 0.7390 | 0.6037 |
| `boots` | 0.8177 | 0.6561 |
| `gloves` | 0.8398 | 0.6707 |
| `forklift` | 0.9411 | 0.6821 |
| `goggles` | 0.9582 | 0.7203 |
| `helmet` | 0.9034 | 0.7566 |
| `vest` | 0.9321 | 0.7639 |
| `Person` | 0.9734 | 0.8396 |
