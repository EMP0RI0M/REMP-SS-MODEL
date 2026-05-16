# WESAD Stress Detection Model

This repository contains a physiological signal processing pipeline and a 1D-CNN model for stress and affect detection using the [WESAD (Wearable Stress and Affect Detection)](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) dataset.

## 🚀 Project Overview
The model classifies physiological signals into three states: **Baseline**, **Stress**, and **Amusement**. It primarily uses wrist-worn sensor data (Empatica E4) including:
- **ACC** (Accelerometer)
- **BVP** (Blood Volume Pulse)
- **EDA** (Electrodermal Activity)
- **TEMP** (Skin Temperature)

## 🏗️ Architecture
- **Model**: 1D-Convolutional Neural Network (CNN)
- **Framework**: TensorFlow / Keras
- **Key Layers**: 1D Conv, Batch Normalization, Global Average Pooling, Dropout.
- **Validation Strategy**: Leave-One-Subject-Out (LOSO) Cross-Validation.

## 📈 Current Training Progress
- **Status**: **RESTARTED** (Fold 1/15) - Training on Subject S2.
- **Architecture**: **HARDENED** (Global Dropout 0.2 + EarlyStopping + ReduceLROnPlateau).
- **Goal**: Improved inter-subject generalization and prevention of overfitting.

## ⚙️ Optimization & Disk Management
Due to the large size of the WESAD dataset (~10GB unzipped) and local disk constraints, the project uses an **Incremental Data Extraction** strategy:
1. `src/prepare_data.py` extracts only one subject at a time from the ZIP file.
2. Preprocesses and saves compact `.npy` files.
3. Immediately deletes raw data to free up space before moving to the next subject.

## 🛠️ How to Run
1. **Setup**: `pip install -r requirements.txt`
2. **Data Preparation**: `python -m src.prepare_data`
3. **Training**: `python -m src.train`

---
## 📝 Training Log (LOSO - Hardened Architecture)

| Fold | Test Subject | Accuracy | Stress Recall | Notes |
|------|--------------|----------|---------------|-------|
| 1    | S2           | *In Progress* | - | First fold of the new hardened brain. |

---
*Maintained by Antigravity AI Assistant*

