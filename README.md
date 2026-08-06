<div align="center">

# 🫁 PneumoScan

**A Deep Learning System for Pneumonia Detection, Localization & Explainability**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*An end-to-end clinical decision support tool that classifies, localizes, and explains pneumonia findings in chest X-rays — powered by a GAN-augmented DenseNet-FPN architecture.*

---

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [App Pages](#-app-pages) · [Results](#-results) · [Dataset](#-dataset) · [License](#-license)

</div>

---

## ✨ Features

| Capability | Description |
|:---|:---|
| 🔬 **Classification** | Binary pneumonia vs. normal classification with calibrated confidence scores |
| 📍 **Localization** | Anchor-free FCOS-style detection head draws bounding boxes around suspected regions |
| 🔥 **Explainability** | Grad-CAM heatmap overlays highlight which regions influenced the model's decision |
| 🧬 **Synthetic Augmentation** | Double Spectral-Norm GAN (DCGAN) generates realistic chest X-rays to handle class imbalance |
| 📊 **Performance Dashboard** | Interactive Plotly charts for ROC curves, confusion matrices, and training curves |
| 📝 **PDF Reports** | One-click downloadable diagnostic reports with patient metadata and visual overlays |
| 📚 **Literature Comparison** | Side-by-side benchmarking against published pneumonia detection methods |

---

## 🧠 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    PneumoScan Pipeline                   │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  DCGAN   │───▸│  Synthetic   │───▸│  Augmented   │   │
│  │Generator │    │  X-Rays      │    │  Dataset     │   │
│  └──────────┘    └──────────────┘    └──────┬───────┘   │
│                                             │           │
│                                             ▼           │
│                                    ┌────────────────┐   │
│                                    │  DenseNet-121  │   │
│                                    │   Backbone     │   │
│                                    └───────┬────────┘   │
│                                            │            │
│                                    ┌───────▼────────┐   │
│                                    │  FPN Neck      │   │
│                                    │  (P3/P4/P5)    │   │
│                                    └───────┬────────┘   │
│                                            │            │
│                              ┌─────────────┼────────┐   │
│                              ▼                      ▼   │
│                     ┌────────────────┐  ┌───────────┐   │
│                     │ Classification │  │ Detection  │   │
│                     │ Head (Sigmoid) │  │ Head (FCOS)│   │
│                     └────────────────┘  └───────────┘   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### Key Components

| Module | File | Purpose |
|:---|:---|:---|
| **DenseNet-FPN Backbone** | `models/densenet_fpn.py` | Feature extraction with multi-scale Feature Pyramid Network |
| **Classification Head** | `models/classifier.py` | Global average pooling → FC → Sigmoid for binary classification |
| **Detection Head** | `models/detector.py` | FCOS-style anchor-free bounding box regression |
| **Full Model** | `models/full_model.py` | Unified model combining backbone + both heads |
| **DCGAN** | `models/dcgan.py` | Double Spectral-Norm GAN for synthetic X-ray generation |
| **Grad-CAM** | `utils/grad_cam.py` | Gradient-weighted Class Activation Maps for explainability |
| **Training** | `training/train_classifier.py` | Focal loss + detection loss training pipeline |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/PneumoScan.git
cd PneumoScan

# Install dependencies
pip install -r requirements.txt
```

### Download the Dataset

Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle and place it in the project root:

```
PneumoScan/
├── chest_xray/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   └── test/
```

### Train the Models

```bash
# Train the GAN for synthetic augmentation
python scripts/train_gan.py

# Train the classifier
python training/train_classifier.py
```

### Launch the App

```bash
streamlit run app/streamlit_app.py
```

The app will open at **http://localhost:8501**.

---

## 🖥️ App Pages

### 1. Diagnose

Upload a chest X-ray (PNG, JPG, JPEG, or DICOM) and receive:
- **Classification** with calibrated confidence score
- **Grad-CAM heatmap** showing regions of interest
- **Bounding boxes** around suspected pneumonia regions
- **Downloadable PDF report**

<div align="center">
<img src="Assests/diagnose_page.png" width="90%" alt="Diagnose Page"/>
</div>

---

### 2. GAN Gallery

Generate synthetic chest X-rays using the trained DCGAN:
- Adjustable slider to generate 1–16 images at a time
- FID score display for generation quality assessment
- Download generated images as a ZIP archive

<div align="center">
<img src="Assests/gan_gallery_page.png" width="90%" alt="GAN Gallery Page"/>
</div>

---

### 3. Performance Dashboard

Interactive evaluation metrics from model training:
- **Metric cards** — Accuracy, AUC, F1, Precision, Recall
- **ROC curve** with AUC annotation
- **Confusion matrix** heatmap
- **Training curves** (loss & accuracy over epochs)

<div align="center">
<img src="Assests/performance_dashboard_page.png" width="90%" alt="Performance Dashboard"/>
</div>

---

### 4. Paper Comparison

Contextualizes PneumoScan against published research:
- Comparison table with architecture, metrics, and limitations
- Bar chart of reported performance across papers
- Analysis of how PneumoScan addresses common research gaps

<div align="center">
<img src="Assests/paper_comparison_page.png" width="90%" alt="Paper Comparison"/>
</div>

---

## 📈 Results

| Metric | Score |
|:---|:---|
| **Accuracy** | 87.5% |
| **AUC** | 1.000 |
| **F1 Score** | 0.889 |
| **Precision** | 0.800 |
| **Recall** | 1.000 |

> **Note:** Results are from a model trained on a subset of the full dataset. Performance improves with more training data and longer training schedules.

---

## 📂 Project Structure

```
PneumoScan/
├── app/
│   └── streamlit_app.py          # Streamlit web application (4 pages)
├── models/
│   ├── full_model.py             # Unified detection + classification model
│   ├── densenet_fpn.py           # DenseNet-121 backbone with FPN
│   ├── classifier.py             # Classification head
│   ├── detector.py               # FCOS-style detection head
│   └── dcgan.py                  # Double Spectral-Norm GAN
├── training/
│   └── train_classifier.py       # Model training pipeline
├── utils/
│   ├── augmentation.py           # Albumentations transforms
│   ├── dataset.py                # PyTorch dataset loaders
│   ├── grad_cam.py               # Grad-CAM implementation
│   └── visualization.py          # Image grid, bounding box drawing
├── scripts/
│   └── train_gan.py              # GAN training script
├── checkpoints/                  # Saved model weights
├── chest_xray/                   # Dataset (not included in repo)
├── config.py                     # Centralized configuration
├── requirements.txt              # Python dependencies
└── LICENSE
```

---

## 📦 Dataset

This project uses the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset by Paul Mooney on Kaggle.

- **5,863** chest X-ray images (JPEG)
- **2 classes:** Normal and Pneumonia
- **3 splits:** Train (5,216), Validation (16), Test (624)

---

## 🛡️ Disclaimer

> This tool is intended for **research and educational purposes only**. It is **not** a certified medical device and should **not** be used for clinical diagnosis. Always consult a qualified healthcare professional for medical decisions.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using PyTorch & Streamlit**

</div>
