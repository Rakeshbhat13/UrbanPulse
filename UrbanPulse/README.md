# UrbanPulse — AI-Based Crowd Safety and Abnormal Movement Detection

UrbanPulse is a computer vision and deep learning crowd monitoring system designed to detect potentially abnormal crowd movement from CCTV and surveillance video footage.

It identifies people using **YOLO11n**, tracks movement trajectories using **ByteTrack**, computes 10-dimensional macroscopic crowd dynamics, classifies temporal sequences using an **LSTM sequence classifier**, and generates debounced alerts on an interactive **Streamlit dashboard**.

> **Research Prototype Disclaimer**: This project detects observable macroscopic crowd movement patterns (e.g., sudden dispersal, rapid directional divergence). It does **not** detect mental states, panic, or intent, and is not a substitute for certified life-safety or emergency systems. All alerts are labeled **Potentially Abnormal Movement** for operator review.

---

## 1. System Architecture

```text
Video / CCTV Footage
        │
        ▼
YOLO11n Person Detection (Class 0, Pretrained)
        │
        ▼
ByteTrack Multi-Person Tracking (Persistent IDs & Trajectories)
        │
        ▼
Frame-Level Crowd Feature Extraction (10 Dimensions)
(person count, avg speed, median speed, speed IQR, speed std, max speed, 
 flow consistency, direction variation, count delta, count delta rolling)
        │
        ▼
Fixed Temporal Sequence Windowing (30 frames / 1s @ 30 FPS, stride 5)
        │
        ▼
Compact LSTM Binary Sequence Classifier
(LSTM(32) → Dense(16, ReLU) → Dropout(0.2) → Sigmoid)
        │
        ▼
Temporal Alert Smoothing (Debounce Engine: 3-window persistence / clear)
        │
        ▼
Interactive Streamlit Monitoring Dashboard
(Overview, CCTV Viewport, Plotly Analytics, Event Timeline, Reports & Exports)
```

---

## 2. Project Directory Structure

```text
UrbanPulse/
├── app/
│   └── app.py                     # 5-section Streamlit monitoring dashboard
├── data/
│   ├── README.md                  # Dataset download instructions
│   ├── umn_annotations.csv        # Frozen UMN clip annotations (v1.0)
│   ├── umn_crowd.avi              # Full UMN dataset video (7,739 frames)
│   ├── umn_crowd_features.csv     # Extracted 10-feature crowd dynamics
│   ├── umn_raw_detections.csv     # 84,692 tracked person bounding boxes
│   └── sample_crowd_panic.mp4     # Sample 120-frame test clip for rapid demo
├── models/
│   ├── README.md                  # Artifact specifications
│   ├── urbanpulse_lstm.keras      # Trained LSTM model weights
│   ├── urbanpulse_scaler.joblib   # Fitted StandardScaler (train clips only)
│   ├── urbanpulse_config.json     # Feature columns & optimal decision threshold
│   └── urbanpulse_eval_metrics.json # True test confusion matrix & classification metrics
├── notebooks/
│   ├── README.md                  # Pipeline mapping
│   └── urbanpulse_colab_training.ipynb # Complete 1-click Google Colab pipeline
├── outputs/                       # Saved analyzed CCTV videos and exports
├── scripts/
│   ├── extract_features.py        # Batch YOLO11n + ByteTrack feature extraction
│   ├── inspect_umn_dataset.py     # Dataset verification & clip boundary audit
│   ├── train_and_evaluate.py      # End-to-end LSTM training & evaluation
│   └── validate_detection.py      # Standalone YOLO11n & ByteTrack verification
├── src/
│   ├── __init__.py
│   ├── alert.py                   # Temporal persistence / debounce state machine
│   ├── annotations.py             # Ground truth clip boundaries & onsets
│   ├── evaluate.py                # Validation threshold tuning & test metrics
│   ├── inference.py               # Sliding-window inference runner
│   ├── pipeline.py                # End-to-end video analysis pipeline
│   ├── sequences.py               # Leakage-safe sequence windowing & clip splits
│   ├── train.py                   # LSTM architecture & training routine
│   └── video_features.py          # Crowd velocity & circular direction features
├── tests/
│   ├── conftest.py                # Pytest path configuration
│   ├── test_alert_logic.py        # Persistence & debounce unit tests
│   ├── test_annotations.py        # Annotation coverage & boundary tests
│   ├── test_detection.py          # YOLO11n & ByteTrack interface tests
│   ├── test_inference.py          # Artifact loading & prediction tests
│   ├── test_pipeline.py           # End-to-end video pipeline integration tests
│   ├── test_sequences.py          # Windowing & leakage prevention tests
│   └── test_video_features.py     # Velocity math & broken track tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 3. Dataset: UMN Unusual Crowd Activity

- **Source**: [University of Minnesota Unusual Crowd Activity](https://www.crcv.ucf.edu/projects/Abnormal_Crowd/) (11 clips across 3 physical scenes: Lawn-1, Indoor-2, Plaza-3).
- **Video Specs**: 7,739 frames @ 30.0 FPS, 320×240 resolution.
- **Leakage Prevention**: Evaluated strictly using clip-held-out splits:
  - **Train (4,290 frames / 55%)**: Clips `[1, 3, 5, 7, 8, 11]`
  - **Validation (1,337 frames / 17%)**: Clips `[4, 9]` (strictly for threshold selection)
  - **Held-Out Test (2,112 frames / 27%)**: Clips `[2, 6, 10]` (strictly for unbiased evaluation)
- **Unresolved Clips**: Clips 5 & 6 (Indoor-2) have visually ambiguous onsets and are flagged as `unresolved` (masked with `label = -1` to avoid label noise).

---

## 4. Model Performance & Evaluation Results

Evaluated on the **Held-Out Test Set** (Clips 2 & 10) with optimal validation threshold (`0.9354`):

| Metric | Normal Movement | Potentially Abnormal Movement | Overall |
|---|:---:|:---:|:---:|
| **Precision** | 1.000 | **0.822** | 0.911 (Macro) |
| **Recall** | 0.968 | **1.000** | 0.984 (Macro) |
| **F1-Score** | 0.984 | **0.902** | 0.943 (Macro) |
| **Accuracy** | — | — | **97.24%** |
| **PR-AUC** | — | — | **0.9804** |
| **ROC-AUC** | — | — | **0.9969** |

### Test Confusion Matrix:
- **True Negatives (TN)**: 245
- **False Positives (FP)**: 8
- **False Negatives (FN)**: **0** *(Detected 100% of abnormal events)*
- **True Positives (TP)**: 37

---

## 5. Getting Started & How to Run

### 1. Installation
Install dependencies:
```bash
python -m pip install -r requirements.txt
```

### 2. Running Automated Tests (28 Tests)
```bash
python -m pytest tests -v
```

### 3. Launching the Interactive Dashboard
```bash
python -m streamlit run app/app.py
```
*Open your browser at `http://localhost:8501` to explore the dashboard.*

### 4. Running Scripts
- **Inspect UMN Dataset & Annotations:**
  ```bash
  python scripts/inspect_umn_dataset.py
  ```
- **Validate YOLO11n & ByteTrack:**
  ```bash
  python scripts/validate_detection.py
  ```
- **Batch Extract Features:**
  ```bash
  python scripts/extract_features.py
  ```
- **Train & Evaluate LSTM Model:**
  ```bash
  python scripts/train_and_evaluate.py
  ```

---

## 6. Google Colab GPU Workflow

For training or extraction on high-resolution external datasets:
1. Open [notebooks/urbanpulse_colab_training.ipynb](notebooks/urbanpulse_colab_training.ipynb) in Google Colab.
2. Select **T4 GPU** runtime.
3. Run all cells to download, extract, train, and export all 4 model artifacts to `models/`.
