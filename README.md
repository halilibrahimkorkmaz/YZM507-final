# Hücre Çekirdeklerinden Görüntü Sekansını Belirleme — Klasik Yöntem A vs Sıfırdan Eğitilen U-Net (Yöntem B)

- **Ad Soyad:** Halil İbrahim Korkmaz
- **Öğrenci No:** `264327009` (`SON_BES = '27009'`)
- **Üniversite / Ders:** Üsküdar Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı — `YZM507 Sayısal Görüntü İşleme` (Final Projesi)
- **Deterministik Rastgelelik Tohumu (`SEED`):** `27009 + 2026 = 29035`
- **GitHub Depo Bağlantısı:** https://github.com/halilibrahimkorkmaz/YZM507-final
- **Commit Kimlikleri:** `git log --oneline` çıktısındaki `LOCK: config + test predictions` ve `Final: metrics + report tables` commit'leri (kimlikler Rapor.pdf ilk sayfasında da verilmiştir).
- **Veri Seti (Yalnızca Eğitim Arşivi):** `https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip`

---

## 1. Proje Amacı ve Yöntem Mimarisi

Bu çalışmada, *Cell Tracking Challenge* **Fluo-N2DH-GOWT1** eğitim arşivindeki `01` (Sınıf `0`) ve `02` (Sınıf `1`, pozitif sınıf) floresan mikroskopi sekansları üzerinde iki paralel segmentasyon yöntemi çalıştırılmakta ve elde edilen çekirdek maskelerinden tek çekirdek ile kare düzeyinde sekans kimliği tahmin edilmektedir:

1. **Yöntem A (Klasik — Vize `Pipeline_D`):** `Gaussian 5×5 (σ=1.2)` → `Logaritmik yoğunluk dönüşümü (p99.9)` → `Küresel Otsu eşikleme` + birleşmiş tam karede (`1024×1024`) doğrulama kümesinde seçilen ortak morfolojik temizleme ve işaretçi kontrollü Watershed ayrıştırması (`post_ma180_d14`: eliptik `Open(3)+Close(5)+HoleFill`, `min_area=180`, `d_min=14`, `h=3.5`, `σ_dist=2.5`).
2. **Yöntem B (Sıfırdan Eğitilen 2B U-Net):** Öğretim elemanının sağladığı `UNet_Starter_v2.ipynb` mimarisi ve hiperparametreleri hiç değiştirilmeden uyarlanan **`UNet_Starter.ipynb`** (`[16, 32, 64, 128]`, darboğaz `256`, `256×256` yama / adım `256`, `Adam lr=0.001`, `BS=8`, `BCEWithLogits+SoftDice`, en çok `30` epoch, `patience=5`, `ST/SEG > 0` hedef, `Sigmoid ≥ 0.50`, `PILOT=False`) + tam karede aynı ortak son işlem çerçevesi.

Her çekirdek için **24 öznitelik** (8 maske-içi birinci derece yoğunluk, 8 geometrik şekil ve `skimage.feature.graycomatrix` kullanılmadan sıfırdan yazılan 8 maske-içi simetrik GLCM dokusu), `D15` çekirdek-içi `[m, M]` normalize doku ve kare başına `24×3 = 72` özet istatistik çıkarılır. Derin öğrenme yalnızca Yöntem B segmentasyonunda kullanılmış; sınıflandırma aşamasında hiçbir `sklearn` sınıflandırıcısı kullanılmadan yalnızca klasik karar kuralları (en yakın Öklid merkezi, tek eşik ve kare içi çoğunluk oyu) ile **32 zorunlu ana deney (`A: D01–D16`, `B: D01–D16`)** ve **3 kontrol incelemesi** yürütülmüştür.

### Ortak Zaman Blokları (`split.csv`)
| Veri Grubu | Kare Aralığı (Her Sekansta) | Sekans Başına Kare | Toplam Kare | Kullanım |
| :--- | :---: | :---: | :---: | :--- |
| **Test (`test`)** | `000–016` | 17 | **34** | Yalnızca `LOCK.json` kilidi ve 1. commit sonrası nihai değerlendirme |
| *Tampon 1 (`buffer`)* | `017–021` | 5 | *10* | *Dışarıda bırakılır (hiçbir aşamada kullanılmaz)* |
| **Doğrulama (`val`)** | `022–037` | 16 | **32** | U-Net erken durdurma, ortak son işlem, `D12` seçimi, 10 kör tahmin |
| *Tampon 2 (`buffer`)* | `038–042` | 5 | *10* | *Dışarıda bırakılır (hiçbir aşamada kullanılmaz)* |
| **Geliştirme (`train`)** | `043–091` | 49 | **98** | U-Net eğitimi, ortak `[lo,hi]`, medyan doldurma, Fisher/Spearman seçimi, z-puanı ve merkezler |

---

## 2. Donanım ve Yazılım Kurulumu

- **U-Net Eğitim ve Tahmin Donanımı (Yöntem B):** Google Colab **NVIDIA Tesla T4 GPU** (`PyTorch 2.14.1+cu130`; 7 epoch toplam eğitim süresi `152.13 sn`, seçilen en iyi ağırlık `best_epoch = 2`, kare başı ortalama U-Net tahmin süresi `65.9252 ms/kare` — tüm karelere sabit ortalama olarak eklenmiştir).
- **Klasik Yöntem A, Son İşlem ve Analiz Donanımı:** `x86_64` CPU (Python `3.12`, kare başı gerçek süre ölçümü).
- **Kurulum:**
  ```bash
  pip install -r requirements.txt
  python tests/smoke_test.py
  ```

---

## 3. Adım Adım Çalıştırma Sırası ve İki Aşamalı GitHub Kilidi

1. **Veri İndirme:** Kod çalıştırıldığında `data/Fluo-N2DH-GOWT1` klasörü mevcut değilse eğitim arşivini resmî adresten (`https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip`) otomatik indirip açar (resmî yarışma test arşivi kullanılmaz).
2. **Adım 1 — U-Net Eğitimi (`UNet_Starter.ipynb`):** Google Colab T4 GPU üzerinde `UNet_Starter.ipynb` (`SON_BES='27009'`, `PILOT=False`) çalıştırılır ve üretilen `UNet_final_29035.zip` arşivi `unet_output/` (Colab Drive'da `/content/drive/MyDrive/YZM507_final/unet_output/`) içine yerleştirilir.
3. **Adım 2 — Kilit Öncesi Çalıştırma (`LOCK_ONLY_BEFORE_COMMIT_1 = True`):** `main.ipynb` içinde Aşama 0–2 çalıştırılır; 10 kör doğrulama tahmini `visual_predictions.csv` dosyasına girildikten sonra `run_stage4_masks()` → `run_stage5()` → `run_stage6()` → `run_stage7(lock_only=True)` çalıştırılır. Kilit öncesinde test (`000–016`) `GT/ST/TRA` okuma sayacı `= 0` doğrulanır; `config.json`, `predictions.csv` ve SHA-256 özetlerini içeren `LOCK.json` üretilir ve **1. Commit (`LOCK: config + test predictions`)** alınır.
4. **Adım 3 — Kilit Doğrulaması ve Test Değerlendirmesi (`LOCK_ONLY_BEFORE_COMMIT_1 = False`):** 1. commit sonrasında `LOCK_ONLY_BEFORE_COMMIT_1 = False` yapılarak `run_stage7(lock_only=False)` (tahminleri yeniden üretip `LOCK.json` SHA-256 özetiyle karşılaştırır; uyuşmazlıkta dosyayı ezmeden durur), `run_stage4_test_metrics()`, `run_stage8(allow_pending_visual=False)` ve `run_stage9_reporting()` çalıştırılır.
5. **Adım 4 — Çıktı Temizleme ve 2. Commit:**
   ```bash
   jupyter nbconvert --clear-output --inplace main.ipynb UNet_Starter.ipynb
   ```
   Ham mikroskopi görüntüleri (`*.tif`), maskeler (`masks_*/`, `unet_output/`), ağırlıklar (`*.pth`), `*.zip`, `visual_key.csv` ve ham mikroskopi pikseli içeren şekiller (`stage1_method_a_pre_post_train.png`, `stage4_ab_pre_post_comparison.png`, `stage8_error_gallery.png`) `.gitignore` ile dışlanmıştır ve GitHub'a yüklenmez.

---

## 4. Kullanılan Haricî Kod ve Kaynaklar

- **`UNet_Starter_v2.ipynb`:** YZM507 dersi kapsamında öğretim elemanı tarafından sağlanan başlangıç U-Net eğitim ve yama birleştirme defteri (`UNet_Starter.ipynb` içinde mimari/hiperparametreler korunarak yalnızca `SON_BES='27009'`, `PILOT=False`, `st` sütunu ve `gpu_name`/`unet_predict_ms_per_frame` kaydı uyarlanmıştır).
- **Vize Klasik Yöntemi (`Pipeline_D`):** Öğrencinin kendi vize çalışmasından (`https://github.com/halilibrahimkorkmaz/YZM507`) birebir taşınmıştır.
- **Açık Kaynak Kütüphaneler:** NumPy, SciPy, OpenCV (`cv2`), scikit-image (`regionprops`, `peak_local_max`, `watershed`), PyTorch, Matplotlib, pandas, tifffile, Pillow. Maske-içi simetrik GLCM matrisi ve en yakın merkez / tek eşik / kare oylama sınıflandırıcıları haricî hazır fonksiyon kullanılmadan proje içinde sıfırdan kodlanmıştır.

---

## 5. Git Kaydı Hakkında Dürüst Not

Çalışma yerel ortamda ve Colab'da geliştirilmiş; ilk Colab koşusunda (kuru deneme) test sonuçları kilitten önce görülmüştür (`config.json` → `dry_run_test_seen_before_lock: true`). Dosyalar GitHub'a yüklenirken `LOCK` commit'i test metrikleri yerelde hesaplandıktan sonra atılmıştır; bu nedenle GitHub commit zaman damgası tek başına test sızıntısı olmadığını kanıtlamaz. Kilit şu mekanizmalarla sağlanmıştır: (i) `LOCK.json` içinde `predictions.csv`, `selection_artifacts.json` ve `best_model.pth` SHA-256 özetleri; (ii) `run_stage7(lock_only=False)` tahminleri yeniden üretip özetleri karşılaştırır, uyuşmazlıkta dosyayı ezmeden durur; (iii) kilit öncesi aşamalarda test `GT/ST/TRA` okuma sayacının `0` olduğunun `config.json` içine kaydı (`prelock_test_ref_read_counts`). Colab kuru denemesindeki `predictions.csv` SHA-256 özeti (`047ac278…e8ba`) yerel yeniden üretimle birebir aynıdır.
