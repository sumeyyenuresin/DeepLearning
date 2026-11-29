# OpenCV ile Nesne Tespiti ve Nesne Takibi 🎯

OpenCV ile klasik bilgisayarlı görü yöntemlerini kullanarak **nesne tespiti** ve **nesne takibi** üzerine yaptığım çalışmalar.
Kenar/köşe algılamadan HOG ile yaya tespitine, tek nesne takip algoritmalarından MOT17 veri setinde çoklu nesne takibine kadar uzanıyor.

*Object detection and object tracking with classical computer vision methods in OpenCV.*

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
[![syntax check](https://github.com/sumeyyenuresin/DeepLearning/actions/workflows/syntax.yml/badge.svg)](https://github.com/sumeyyenuresin/DeepLearning/actions/workflows/syntax.yml)

## 📚 İçerik

### 🔍 Nesne Tespiti — [`opencvNesneTespiti`](opencvNesneTespiti)

| Klasör | Konu |
|---|---|
| [Kenar Algilama](opencvNesneTespiti/Kenar%20Algilama) | Canny ile kenar algılama |
| [Kose Algilama](opencvNesneTespiti/Kose%20Algilama) | Harris / Shi-Tomasi köşe algılama |
| [Kontur Algilama](opencvNesneTespiti/Kontur%20Algilama) | Kontur bulma ve çizme |
| [RenkIleNesneTespiti](opencvNesneTespiti/RenkIleNesneTespiti) | HSV renk aralığıyla nesne tespiti |
| [SablonEsleme](opencvNesneTespiti/SablonEsleme) | Şablon eşleme (template matching) |
| [ozellikEsleme](opencvNesneTespiti/ozellikEsleme) | ORB ve SIFT ile özellik eşleme |
| [Havza](opencvNesneTespiti/Havza) | Watershed algoritmasıyla nesne ayırma |
| [yuzTanima](opencvNesneTespiti/yuzTanima) | Haar cascade ile yüz tespiti |
| [kediYuzuTanima](opencvNesneTespiti/kediYuzuTanima) | Haar cascade ile kedi yüzü tespiti |
| [customCascade](opencvNesneTespiti/customCascade) | Pozitif/negatif görüntülerle kendi cascade sınıflandırıcımı eğitme |
| [YayaAlgilama](opencvNesneTespiti/YayaAlgilama) | HOG + SVM ile yaya tespiti |
| [NesneTespiti](opencvNesneTespiti/NesneTespiti) | Aynı resimde Canny kenar tespiti, Haar cascade yüz tespiti ve HOG insan tespitini birlikte uygulama |

### 🏃 Nesne Takibi — [`opencvNesneTakibi`](opencvNesneTakibi)

| Klasör | Konu |
|---|---|
| [ortalamaKayma](opencvNesneTakibi/ortalamaKayma) | Mean Shift ile yüz takibi |
| [KesifselVeriAnalizi](opencvNesneTakibi/KesifselVeriAnalizi) | MOT17 veri setinin keşifsel veri analizi |
| [tracingAlgoritmalari](opencvNesneTakibi/tracingAlgoritmalari) | BOOSTING, MIL, KCF, TLD, MedianFlow, MOSSE ve CSRT takip algoritmalarının karşılaştırılması |
| [multiObjectTracing](opencvNesneTakibi/multiObjectTracing) | MOT17-04 videosunda çoklu nesne takibi |

## 🚀 Kurulum

```bash
git clone https://github.com/sumeyyenuresin/DeepLearning.git
cd DeepLearning
pip install -r requirements.txt
```

> **Not:** Takip algoritmalarının bir kısmı (`TrackerBoosting`, `TrackerTLD`, `TrackerMOSSE` vb.)
> `opencv-contrib-python` paketinde ve yeni OpenCV sürümlerinde `cv2.legacy` altında bulunur.

## 📦 Veri seti

Nesne takibi bölümünde [MOT17](https://motchallenge.net/data/MOT17/) veri setinin `MOT17-04` dizisi kullanıldı.

## 🛠 Kullanılan teknolojiler

Python · OpenCV · NumPy · Matplotlib · pandas · seaborn
