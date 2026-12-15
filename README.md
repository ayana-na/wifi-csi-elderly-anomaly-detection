# Privacy-Preserving Wi-Fi Sensing with Animated Avatar Visualization for Elderly Anomaly Detection

**Samsung Innovation Campus | AI Course – Capstone Project**

**Team:** Catalysts  
**Project Status:** In Progress  
**Repository:** `wifi-csi-elderly-anomaly-detection`

---

## 1. Project Overview

This project aims to develop and evaluate a privacy-preserving, camera-free human activity recognition and anomaly detection system using Wi-Fi Channel State Information (CSI).

The project is motivated by the safety and well-being of older adults living alone. It investigates how changes in wireless signals caused by human movement can be used to recognize activities and identify potentially abnormal events without requiring cameras or wearable devices.

The proposed solution combines classical machine learning, deep learning, leakage-aware evaluation, robustness analysis, anomaly detection, and an interactive dashboard featuring an animated avatar.

## 2. Project Objectives

The main objectives are:

- Recognize human activities using Wi-Fi CSI signals.
- Investigate data leakage caused by overlapping sliding windows.
- Develop and compare classical machine learning and deep learning models.
- Evaluate model robustness under simulated signal perturbations.
- Implement an additional anomaly detection layer.
- Develop an interactive Streamlit dashboard with an animated avatar.
- Provide reproducible experiments and transparent evaluation results.

## 3. Dataset Description

The project uses the public **UT-HAR dataset**, through its processed release in the SenseFi benchmark.

### Dataset Characteristics

| Property | Description |
|---|---|
| Dataset | UT-HAR |
| Total samples | 4,973 |
| Training samples | 3,977 |
| Validation samples | 496 |
| Test samples | 500 |
| Sample dimensions | 250 × 90 |
| Antennas | 3 |
| Subcarriers | 30 |
| Activity classes | 7 |
| Recording environment | One environment |

Each sample contains 250 packets and 90 signal values, representing 3 antennas × 30 subcarriers.

### Activity Classes

The seven activities are:

- Lie down
- Fall
- Walk
- Pick up
- Run
- Sit down
- Stand up

**Note:** The numerical label-to-activity mapping must be verified before final model interpretation.

### Dataset Limitations

The dataset was collected in a single environment. The exact participant and recording setup of the released files cannot be fully confirmed.

Consequently, the project will not claim verified generalization across rooms, people, devices, through-wall conditions, or real elderly home environments.

The system is an academic prototype, not a clinically validated monitoring solution.

## 4. Technical Methodology

### 4.1 Data Loading and Verification

- Load the provided NumPy binary data files.
- Validate array dimensions and data types.
- Verify label ranges and activity mapping.
- Examine class distributions.
- Document the original train, validation, and test partitions.

### 4.2 Exploratory Data Analysis (EDA)

- Visualize CSI amplitude patterns.
- Examine signal-level variations.
- Investigate motion-related signal characteristics.
- Compare signal patterns across activity classes.

### 4.3 Feature Engineering

The planned features include:

- Mean signal amplitude over time.
- Standard deviation.
- Mean step-to-step change.
- Maximum step-to-step change.
- Optional moving-average smoothing.
- Additional spectral features for exploration.

### 4.4 Leakage-Aware Evaluation

The dataset uses overlapping sliding windows, meaning neighboring samples may share identical time-steps.

The project investigates this issue through:

- Identifying samples that share exact time-steps.
- Linking overlapping samples into groups.
- Analyzing group sizes and overlap.
- Constructing group-aware data splits.
- Comparing conventional and group-aware evaluation.

The original released test set will remain locked until final evaluation. Its relationship with training windows must also be addressed when constructing the final evaluation protocol.

If only a small number of independent groups remain, grouped cross-validation will be considered.

### 4.5 Classical Machine Learning

A Random Forest model will serve as the primary classical baseline, trained using engineered CSI features.

Additional baseline models:

- K-Nearest Neighbors (KNN).
- Support Vector Machine (SVM).
- Gradient Boosting.

Feature importance and comparative performance will be investigated.

### 4.6 Deep Learning

A 1D Convolutional Neural Network (1D-CNN) will be developed using TensorFlow/Keras.

The CNN will:

- Learn temporal and signal-related patterns directly from CSI windows.
- Use normalization based on training-set statistics.
- Address class imbalance through balanced class weights.
- Be evaluated against classical baselines.

The follow-up CNN optimisation and simulated-robustness workflow is documented in [`experiments/deep_learning/1d_cnn/README.md`](experiments/deep_learning/1d_cnn/README.md).

### 4.7 Robustness Analysis

Models will be tested under simulated signal perturbations:

- Gaussian noise.
- Per-sample signal-level shifts.
- Smoothing as a mitigation.
- Noise augmentation during training.

Repeated random seeds will be used to quantify variability.

These experiments simulate signal perturbations and do not establish generalization to new rooms or devices.

### 4.8 Anomaly Detection

An additional anomaly detection component will be investigated using:

- Autoencoder.
- Isolation Forest.

The anomaly detector will be trained on normal activity data and evaluated against the selected abnormal activity after verifying the label mapping.

Its contribution beyond the activity classifier's fall prediction will be explicitly evaluated.

Alert thresholds will be selected using validation data and a documented false-alarm analysis.

### 4.9 Interactive Dashboard

A Streamlit dashboard will be developed to demonstrate the system.

Planned features:

- Recorded CSI sample replay.
- Predicted activity display.
- Activity timeline.
- Anomaly alerts.
- Animated avatar reflecting the predicted activity.
- Visualization of model outputs.

## 5. Evaluation Metrics

The project will report:

- Macro-F1 Score.
- Per-class Precision.
- Per-class Recall.
- Confusion Matrix.
- ROC-AUC for anomaly detection.
- Robustness performance under simulated perturbations.
- Variability across repeated runs.
- Statistical uncertainty where appropriate.

Results will distinguish conventional evaluation from leakage-aware evaluation.

## 6. Repository Structure

```text
wifi-csi-elderly-anomaly-detection/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── notebooks/
│   ├── data_verification/
│   ├── eda/
│   ├── feature_engineering/
│   ├── model_experiments/
│   ├── robustness_analysis/
│   └── anomaly_detection/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   ├── anomaly_detection/
│   └── utils/
│
├── models/
│   ├── classical_ml/
│   ├── deep_learning/
│   └── anomaly_detection/
│
├── splits/
│   ├── group_analysis/
│   └── group_aware_split/
│
├── experiments/
│   ├── classical_ml/
│   ├── deep_learning/
│   ├── robustness/
│   └── anomaly_detection/
│
├── dashboard/
│   ├── components/
│   ├── assets/
│   └── pages/
│
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── final_report/
│   └── presentation/
│
├── tests/
│
├── README.md
├── requirements.txt
├── CONTRIBUTING.md
└── .gitignore
```

## 7. Team Members and Responsibilities

**Team Name: Catalysts**

| Member | Responsibilities |
|---|---|
| Aya Nassr | Team leadership, project coordination, 1D-CNN, robustness and evaluation, final integration |
| Anthony Bou Doumeth | Data engineering, shared code library, data loading and validation, repository setup, group-aware split |
| Perla Samaha | Data verification, label mapping, split documentation, overlap and grouping analysis |
| Jad Kassem | EDA, feature engineering, spectral feature exploration, classical ML baselines |
| Jean-Pierre Nakhoul | Anomaly detection using Autoencoder or Isolation Forest, ROC-AUC analysis |
| Raneem Mahmoud | Streamlit dashboard, animated avatar, alerts and demonstration |

**Report and Presentation:** All team members.

## 8. Expected Deliverables

1. Reproducible Wi-Fi CSI data processing pipeline.
2. Verified dataset labels and documented data partitions.
3. Overlap and group-aware evaluation methodology.
4. Classical machine learning baselines.
5. Trained 1D-CNN model.
6. Robustness analysis under simulated perturbations.
7. Anomaly detection component.
8. Interactive Streamlit dashboard with animated avatar.
9. Final technical report and presentation.

## 9. Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/ayana-na/wifi-csi-elderly-anomaly-detection.git
cd wifi-csi-elderly-anomaly-detection
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 10. Data Management and Reproducibility

- Original dataset files are not stored in this repository.
- Dataset sources and processing steps must be documented.
- Raw and processed data must follow the repository's `.gitignore` rules.
- Model artifacts should be versioned and stored separately when necessary.
- Experiments should record configuration, random seeds, and evaluation results.
- The final test set must not be used for model selection or tuning.

## 11. Project Schedule

| Period | Planned Activities |
|---|---|
| Nov 25–30 | Dataset selection, validation, baseline models and overlap inspection |
| Dec 1–3 | Label verification, group-aware split and baseline comparison |
| Dec 4–8 | 1D-CNN, robustness, augmentation and anomaly detection |
| Dec 9–11 | Dashboard integration, repeated experiments and figures |
| Dec 12–14 | Final experiments, report and presentation |
| Dec 15–16 | Demo rehearsal and submission |

## 12. References

- Yousefi et al. (2017). UT-HAR dataset. IEEE Communications Magazine, 55(10).
- Yang et al. (2023). SenseFi benchmark. Patterns.

---

**Samsung Innovation Campus – AI Course**  
**Team Catalysts | Capstone Project**