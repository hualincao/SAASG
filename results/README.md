# SAASG

A Multi-Source Time-Weighted Dynamic Time Warping framework for large-scale crop mapping with spatial transfer.

---

## 📌 Overview

This repository implements a **multi-source phenology-based crop mapping framework** for large-scale agricultural monitoring under strong spatial heterogeneity.

The framework consists of:

* Standard Multi-Phase Feature Curve (**S-MPFC**) construction
* Multi-Source Time-Weighted Dynamic Time Warping (**MS-TWDTW**)
* Grid-based spatial transfer with iterative sample generation
* Machine learning-based classification using multi-source features

It integrates **Sentinel-1 SAR** and **Sentinel-2 optical time-series data**, along with texture and terrain information, to improve classification robustness.

---

## 📁 Project Structure

```
SAASG/
├── gee/
│   ├── data_preprocess.py        # Sentinel-1 / Sentinel-2 preprocessing
│   └── feature_extraction.py     # Spectral indices, CNDVI, SAR features
│
├── python/
│   ├── 01_build_smpfc.py         # Build standard phenological curves
│   ├── 02_ms_twdtw.py            # MS-TWDTW similarity calculation
│   ├── 03_grid_transfer.py       # Spatial transfer & sample expansion
│   ├── 04_classifier.py          # Multi-source classification (Random Forest)
│   └── utils_gee.py              # Feature construction utilities
│
├── data/
│   ├── samples.shp  # Sample points (training/validation)
│   ├── samples.dbf
│   ├── samples.shx
│   ├── samples.prj
│   └── samples.cpg
│   ├── roi_file.shp  # AZE
│   ├── roi_file.dbf
│   ├── roi_file.shx
│   ├── roi_file.prj
│   └── roi_file.cpg
│
├── results/                      # Output results
├── result_img.png                # Example classification result
├── requirements.txt
└── README.md
```

---

## ⚙️ Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

### Main dependencies

* earthengine-api
* geemap
* numpy
* scipy
* scikit-learn
* tqdm

---

## 🌍 Google Earth Engine Setup

Authenticate Earth Engine:

```bash
earthengine authenticate
```

Initialize in Python:

```python
import ee
ee.Initialize()
```

---

## 🚀 Workflow

### 1️⃣ Build Standard Phenological Curve

```bash
python python/01_build_smpfc.py
```

Output:

```
results/mean_curve.npy
results/time.npy
```

---

### 2️⃣ Run MS-TWDTW

```bash
python python/02_ms_twdtw.py
```

---

### 3️⃣ Grid-based Spatial Transfer

```bash
python python/03_grid_transfer.py
```

---

### 4️⃣ Multi-source Classification (NEW)

```bash
python python/04_classifier.py
```

This step performs:

* Multi-temporal feature construction
* Sentinel-1 + Sentinel-2 feature fusion
* Texture feature extraction (GLCM)
* CNDVI calculation (core feature)
* Random Forest training with automatic tuning
* Pixel-wise classification and probability output
* Morphological post-processing

---

## 📊 Features Used

| Category     | Features                                   |
| ------------ | ------------------------------------------ |
| Optical      | NDVI, LSWI, GCVI, MNDWI, NDBI              |
| Texture      | GLCM (contrast, entropy, correlation, ASM) |
| SAR          | VV, VH, RVI, VVVH                          |
| Phenology    | Multi-temporal stack, NDVI difference      |
| Core Feature | ⭐ CNDVI (texture-constrained NDVI)         |
| Terrain      | Elevation, Slope                           |

---

## 🧠 Method Highlights

* Multi-source feature fusion (SAR + optical + texture)
* Phenology-aware matching via MS-TWDTW
* Novel **CNDVI feature** integrating texture constraints
* Multi-temporal feature stacking strategy
* Grid-based spatial transfer with iterative sample generation
* Random Forest classification with automatic parameter tuning

---

## 🖼️ Example Result

![Classification Result](result_img.png)

---

## 📄 Citation

If you use this code, please cite:

```
A Spatially-Adaptive Automated Sample Generation Framework via Multi-Source Phenological Fusion for Large-Scale Crop Mapping: Demonstrated on Peanuts in Shandong, China
```

---

## 📬 Contact

For questions or collaboration:

* Author: hualin cao
* Email: [2176518050@qq.com](mailto:2176518050@qq.com)

---
