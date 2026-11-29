# Özellik Seçimi ve SHAP Tabanlı Makine Öğrenmesi Modelleri ile DDoS Saldırı Tespiti

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6%2B-2E8B57)
![SHAP](https://img.shields.io/badge/XAI-SHAP-FF4B4B)
![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-6C5CE7)

---

## Proje Özeti

Bu proje, **CIC-IDS2017** ağ trafiği veri seti üzerinde Dağıtık Hizmet Engelleme (**DDoS**) saldırılarını yüksek doğruluk ve düşük gecikmeyle tespit etmek için geliştirilmiş modüler bir makine öğrenmesi ve açıklanabilir yapay zeka (XAI) hattıdır.

Çalışmada:
1. Veri sızıntısını (*data leakage*) önleyecek şekilde veri temizleme, katmanlı bölümleme (%80/%20) ve yalnızca eğitim seti üzerinde ölçeklendirme (`StandardScaler`) uygulanmıştır.
2. Yalnızca eğitim seti kullanılarak **Random Forest Özellik Önemi** ile **78 özellikten en etkili 15 özellik** seçilmiştir (%80,8 boyut azaltma).
3. **5 farklı makine öğrenmesi modeli** (Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM) hem 78 hem de 15 özellikte doğruluk metrikleri ve test tahmin süresi (ms) açısından karşılaştırılmıştır.
4. En dengeli ve yüksek performanslı model (**15 özellikli XGBoost**) üzerinde **SHAP (SHapley Additive exPlanations)** analizi yapılarak model kararları yorumlanabilir hale getirilmiştir.

---

## Metodoloji ve Veri Hattı (Pipeline)

```text
Ham CIC-IDS2017 CSV (225.745 satır, 79 sütun)
        │
        ▼  src/preprocessing.py
Temizleme (34 inf/NaN + 2.629 duplicate silindi → 223.082 satır, 78 özellik)
        │
        ▼  %80 / %20 Katmanlı Bölme (stratify=y, random_state=42)
        │  StandardScaler (fit yalnızca X_train üzerinde!)
        ▼  src/feature_selection.py
Random Forest Özellik Seçimi (yalnızca X_train → 78'den 15 özellik)
        │
        ▼  src/models.py
5 Model Karşılaştırması (78 Özellik vs 15 Özellik | Doğruluk + Hız)
        │
        ├──▶ src/visualization.py  → Grafikler (results/*.png)
        └──▶ src/explainability.py → XGBoost SHAP Analizi (results/shap_*.png)
```

---

## Klasör Yapısı

```text
YZL_405_Part2/
├── data/                        # Veri seti buraya yerleştirilir (.gitignore ile hariç tutulur)
│   └── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # Veri okuma, inf/NaN/duplicate temizliği, split ve StandardScaler
│   ├── feature_selection.py     # Yalnızca train üzerinde 78 -> 15 özellik seçimi
│   ├── models.py                # 5 modelin eğitimi, metrikler ve tahmin süresi (ms) ölçümü
│   ├── visualization.py         # Karşılaştırma, özellik önemi, ROC ve Confusion Matrix grafikleri
│   └── explainability.py        # En iyi model (XGBoost) için SHAP analizi ve grafikleri
├── results/                     # Otomatik üretilen özet tablolar (CSV) ve grafikler (PNG, 300 dpi)
├── main.py                      # Tüm hattı uçtan uca tek komutla çalıştıran ana dosya
├── requirements.txt             # Proje bağımlılıkları
├── .gitignore
└── README.md
```

---

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama
```bash
git clone https://github.com/OmerFarukAY/Explainable-DDoS-Detection-SHAP.git
cd Explainable-DDoS-Detection-SHAP

python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> **macOS Notu:** XGBoost ve LightGBM için OpenMP kütüphanesi gereklidir. Kurulu değilse: `brew install libomp`

### 2. Veri Setini Yerleştirme
Resmi **CIC-IDS2017** veri seti sayfasından ([UNB Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html)) veya Kaggle üzerindeki `MachineLearningCSV` arşivinden, 8 ağ trafiği dosyasından **yalnızca Cuma öğleden sonra DDoS trafiğini içeren** `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` dosyasını indirip `data/` klasörüne yerleştirin:
```text
data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

### 3. Projeyi Uçtan Uca Çalıştırma
```bash
python main.py
```
Bu komut tüm veri ön işleme, özellik seçimi, 5 modelin 78 ve 15 özellikteki değerlendirmesi, grafik üretimi ve SHAP analizini sırayla çalıştırarak tüm çıktıları `results/` klasörüne kaydeder (`random_state=42` ile tamamen yeniden üretilebilir).

---

## Deneysel Sonuçlar

Temizlenen veri seti **223.082** kayıt (**%42,62 BENIGN**, **%57,38 DDoS**) içermektedir. Modeller **44.617** test örneği üzerinde değerlendirilmiştir:

| Model | Özellik Seti | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Eğitim (sn) | Tahmin (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 78 Özellik | 0.9980 | 0.9976 | 0.9990 | 0.9983 | 0.9998 | 0.44 | 1.33 |
| Decision Tree | 78 Özellik | 0.9998 | 0.9998 | 0.9999 | 0.9998 | 0.9998 | 1.03 | 3.42 |
| Random Forest | 78 Özellik | 0.9999 | 1.0000 | 0.9999 | 0.9999 | 1.0000 | 2.43 | 27.07 |
| **XGBoost** | **78 Özellik** | **0.99998** | **1.0000** | **0.99996** | **0.99998** | **1.0000** | **0.52** | **37.50** |
| LightGBM | 78 Özellik | 0.99998 | 1.0000 | 0.99996 | 0.99998 | 1.0000 | 0.96 | 16.49 |
| Logistic Regression | 15 Özellik | 0.9688 | 0.9504 | 0.9977 | 0.9735 | 0.9826 | 0.17 | 0.67 |
| Decision Tree | 15 Özellik | 0.9997 | 0.9998 | 0.9996 | 0.9997 | 0.9999 | 0.31 | 1.52 |
| Random Forest | 15 Özellik | 0.9997 | 0.9999 | 0.9996 | 0.9997 | 1.0000 | 1.07 | 27.58 |
| **XGBoost** | **15 Özellik** | **0.99982** | **1.0000** | **0.99969** | **0.99984** | **1.0000** | **0.23** | **9.90** |
| LightGBM | 15 Özellik | 0.99980 | 0.99996 | 0.99969 | 0.99982 | 1.0000 | 0.61 | 17.28 |

### Öne Çıkan Bulgular
- **Boyut Azaltma Etkisi (%80,8):** Özellik sayısı 78'den 15'e düşürüldüğünde **XGBoost** modelinde F1 skoru neredeyse hiç değişmeden (`0.99998 → 0.99984`) eğitim süresi **%56** (`0.52 sn → 0.23 sn`), test tahmin süresi ise ciddi oranda kısalmıştır (`9.90 ms / 44.617 akış`).
- **Sıfır Yanlış Alarm:** 15 özellikli **XGBoost**, 44.617 test örneğinde `Precision = 1.0000` (`FP = 0`) elde ederek hiçbir normal (BENIGN) trafiği yanlışlıkla engellememiştir (toplam yalnızca 8 kaçırılan saldırı, `FN = 8`).
- **SHAP Açıklanabilirlik Bulgusu:** Karar üzerinde en etkili özellikler `Fwd Packet Length Max`, `Subflow Fwd Bytes`, `Init_Win_bytes_forward`, `Fwd Packet Length Mean` ve `Destination Port` olmuştur. Ayrıca SHAP analizi, Random Forest önem skorunda yüksek çıkan ancak diğer özelliklerle doğrusal bağımlı (*collinear*) olan `Avg Fwd Segment Size` ve `Total Length of Fwd Packets` sütunlarının XGBoost tarafından gereksiz görülerek sıfırlandığını ortaya çıkarmıştır.

---

## Görsel Sonuçlar

### 1. Model Performans ve Tahmin Hızı Karşılaştırması (78 vs 15 Özellik)
![Model Karşılaştırması](results/model_comparison.png)

### 2. ROC Eğrileri (15 Özellik)
![ROC Eğrileri](results/roc_curves.png)

### 3. En İyi Model Karışıklık Matrisi (XGBoost — 15 Özellik)
<p align="center">
  <img src="results/confusion_matrix_best.png" width="520" alt="Karışıklık Matrisi - XGBoost"/>
</p>

### 4. Özellik Seçimi ve SHAP Açıklanabilirlik Analizi
| Random Forest Özellik Önemi (İlk 15) | XGBoost SHAP Özet (Beeswarm) |
| :---: | :---: |
| ![Özellik Önemi](results/feature_importance.png) | ![SHAP Beeswarm](results/shap_summary_beeswarm.png) |

<p align="center">
  <img src="results/shap_importance_bar.png" width="600" alt="SHAP Ortalama Mutlak Etki"/>
</p>

---

## Üretilen Çıktılar (`results/`)

| Dosya | Açıklama |
|---|---|
| `results/model_comparison.csv` | 5 modelin 78 ve 15 özellikteki tüm metrik ve süre sonuçları |
| `results/feature_importance.csv` | Random Forest 78 özellik önem sıralaması |
| `results/shap_importance.csv` | XGBoost (15 özellik) ortalama mutlak SHAP değerleri |
| `results/feature_importance.png` | Seçilen en önemli 15 özelliğin yatay çubuk grafiği |
| `results/model_comparison.png` | 78 vs 15 özellik F1-Skoru ve tahmin süresi (ms) karşılaştırması |
| `results/roc_curves.png` | 5 modelin ROC eğrileri (genel görünüm + sol üst köşe detayı) |
| `results/confusion_matrix_best.png` | En iyi modelin (XGBoost - 15 Özellik) TN/FP/FN/TP matrisi |
| `results/shap_summary_beeswarm.png` | SHAP özet (beeswarm) grafiği |
| `results/shap_importance_bar.png` | SHAP ortalama mutlak etki sıralaması |

---

## Veri Seti Kaynağı

- **Resmi Kaynak:** [CIC-IDS2017 — Canadian Institute for Cybersecurity (UNB)](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Kullanılan Alt Dosya:** `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (Cuma öğleden sonra BENIGN + DDoS ağ akışları)
- **Atıf:** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP 2018.
