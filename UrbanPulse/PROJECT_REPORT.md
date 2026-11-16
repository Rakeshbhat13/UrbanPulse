# UrbanPulse: AI-Based Crowd Monitoring and Abnormal Movement Detection System

**Course Project:** Neural Networks and Deep Learning (NNDL)  
**System Name:** UrbanPulse  
**Technology Stack:** Python, YOLO11n, ByteTrack, OpenCV, TensorFlow/Keras, Scikit-Learn, Streamlit, Plotly  

---

## Abstract

Crowd safety monitoring in dense urban spaces, transportation hubs, and public venues is a critical task for proactive incident response and casualty prevention. Traditional video surveillance relies heavily on human operators, leading to fatigue, delayed anomaly detection, and subjective assessment. In this work, we propose and implement **UrbanPulse**, an end-to-end computer vision and deep learning system that detects potentially abnormal macroscopic crowd movements from CCTV video streams.

The proposed architecture adopts a hierarchical modular design:
1. Pretrained **YOLO11n** performs low-latency person detection on video frames.
2. **ByteTrack** associates bounding boxes across frames using Kalman filter state prediction and Hungarian linear assignment, handling occlusions and maintaining trajectory identities.
3. A 10-dimensional macroscopic kinematic feature vector is extracted per frame, encoding density, velocity statistics (mean, median, IQR, max), count dynamics, and directional coherence via circular directional statistics.
4. A compact **Long Short-Term Memory (LSTM)** sequence model classifies 30-frame temporal windows into normal movement and potentially abnormal movement patterns.
5. A bi-directional debounce persistence engine filters transient output spikes, enforcing temporal continuity before raising or clearing alerts.
6. An interactive **Streamlit dashboard** visualizes real-time analytics, displays annotated playback, and exports structured CSV telemetry and video reports.

Evaluated on the benchmark **University of Minnesota (UMN) Unusual Crowd Activity Dataset** using a strictly held-out, clip-based partition scheme, UrbanPulse achieved **97.24% classification accuracy**, **1.000 recall** on abnormal crowd dispersals (zero false negatives), **0.822 precision**, an **F1-score of 0.902**, and a **PR-AUC of 0.9804**.

---

## 1. Introduction & Problem Statement

### 1.1 Motivation
Crowd anomalies—such as sudden panic dispersals, rapid stampedes, or unexpected counter-flow movements—often precede catastrophic crowd crushing incidents or security emergencies. Early visual detection of macroscopic crowd velocity surges and directional scattering provides operators with vital situational awareness.

### 1.2 Core Challenges
1. **Hardware Constraints:** Surveillance systems must frequently operate on edge devices or standard workstation CPUs without dedicated GPU acceleration.
2. **Temporal Correlation:** Single-frame spatial detection cannot distinguish between calm standing crowds and sprinting crowds; temporal modeling across consecutive frames is mandatory.
3. **Data Leakage in Academic Datasets:** Temporal video sequences exhibit high autocorrelation. Random train/test frame splitting causes severe data leakage. Evaluation must partition whole independent video clips.
4. **False Alarm Mitigation:** Tracking jitter, momentary occlusions, or individual running persons can cause isolated anomaly spikes, leading to alarm fatigue. A persistence/debounce state machine is necessary.

---

## 2. Mathematical Formulation & Kinematics

### 2.1 Person-Level Velocity and Direction
For a tracked person $i$ at frame $t$ with bounding box center $(x_{i,t}, y_{i,t})$ and sampling rate $f$ (FPS):

1. **Displacement:**
   $$\Delta x_{i,t} = x_{i,t} - x_{i,t-1}, \quad \Delta y_{i,t} = y_{i,t} - y_{i,t-1}$$
   $$\text{distance}_{i,t} = \sqrt{(\Delta x_{i,t})^2 + (\Delta y_{i,t})^2}$$

2. **Speed (pixels per second):**
   $$\text{speed}_{i,t} = \text{distance}_{i,t} \times f$$

   *Note: Velocity is explicitly computed in pixels/sec. Real-world physical velocity ($\text{m/s}$) is not asserted without multi-planar extrinsic camera calibration.*

3. **Broken Track Protection:**
   $$\text{speed}_{i,t} = \begin{cases} \text{distance}_{i,t} \times f & \text{if } t - t_{\text{prev}} = 1 \\ \text{NaN} & \text{if } t - t_{\text{prev}} > 1 \text{ (occlusion / re-entry)} \end{cases}$$

4. **Circular Directional Statistics:**
   Because angular coordinates exhibit circular discontinuity ($\pm 180^\circ$ wraparound), direction is decomposed into orthogonal components:
   $$\theta_{i,t} = \text{atan2}(\Delta y_{i,t}, \Delta x_{i,t})$$
   $$s_{i,t} = \sin(\theta_{i,t}), \quad c_{i,t} = \cos(\theta_{i,t})$$

### 2.2 Crowd-Level Feature Aggregation (10 Dimensions)
For a frame $t$ with $N_t$ active individuals ($M_t$ possessing valid velocity measurements):

| Metric | Mathematical Definition | Physical Meaning |
|---|---|---|
| **$f_1$: Person Count** | $N_t = \sum_i 1$ | Instantaneous crowd occupancy |
| **$f_2$: Average Speed** | $\mu_v = \frac{1}{M_t} \sum_{i=1}^{M_t} \text{speed}_{i,t}$ | Mean crowd velocity |
| **$f_3$: Median Speed** | $\tilde{v} = \text{median}(\{\text{speed}_{i,t}\})$ | Robust crowd velocity (resistant to tracking noise) |
| **$f_4$: Speed IQR** | $\text{IQR}_v = Q_3(v) - Q_1(v)$ | Non-parametric dispersion of speeds |
| **$f_5$: Speed Std** | $\sigma_v = \sqrt{\frac{1}{M_t} \sum (\text{speed}_{i,t} - \mu_v)^2}$ | Standard velocity variance |
| **$f_6$: Maximum Speed** | $v_{\max} = \max_i (\text{speed}_{i,t})$ | Fastest outlier individual (initiator of surge) |
| **$f_7$: Flow Consistency** | $R = \sqrt{\bar{s}^2 + \bar{c}^2} \in [0, 1]$ | Mean resultant length ($1 = \text{laminar flow}, 0 = \text{chaotic}$) |
| **$f_8$: Direction Variation** | $S = 1 - R \in [0, 1]$ | Circular variance ($0 = \text{aligned}, 1 = \text{radial panic dispersal}$) |
| **$f_9$: Count Delta** | $\Delta N_t = N_t - N_{t-1}$ | Rate of crowd ingress/egress |
| **$f_{10}$: Rolling Delta** | $\frac{1}{3} \sum_{k=0}^2 |\Delta N_{t-k}|$ | Short-term crowd volatility |

---

## 3. Deep Learning Architecture

### 3.1 LSTM Recurrent Network
To capture temporal dynamics over time, a sequence of $T=30$ consecutive frames ($\approx 1.0$ second) with a sliding stride of $S=5$ frames is fed into an LSTM network:

$$\mathbf{X}_{\tau} \in \mathbb{R}^{30 \times 10}$$

```text
Input Sequence (30, 10)
        │
        ▼
LSTM Layer (32 hidden units, recurrent dropout = 0.2)
        │
        ▼
Dense Layer (16 units, ReLU activation)
        │
        ▼
Dropout Layer (dropout rate = 0.2)
        │
        ▼
Dense Layer (1 unit, Sigmoid activation)
        │
        ▼
Anomaly Probability P(Abnormal | X) ∈ [0, 1]
```

### 3.2 Loss Function & Class Imbalance
Crowd anomalies are rare relative to normal movement. To counteract label imbalance, weighted binary cross-entropy was applied:

$$\mathcal{L} = -\frac{1}{N} \sum_{k=1}^N \left[ w_1 \cdot y_k \log(\hat{y}_k) + w_0 \cdot (1 - y_k) \log(1 - \hat{y}_k) \right]$$

Where:
$$w_0 = \frac{N_{\text{total}}}{2 \cdot N_{\text{normal}}} = 0.628, \quad w_1 = \frac{N_{\text{total}}}{2 \cdot N_{\text{abnormal}}} = 2.453$$

---

## 4. Dataset & Experimental Methodology

### 4.1 Benchmark Dataset
- **UMN Unusual Crowd Activity Dataset:** 11 video clips concatenated into a 7,739-frame sequence (30 FPS, 320×240 resolution, 4m 18s).
- **Physical Scenes:** Lawn (Clips 1–2), Indoor Corridor (Clips 3–8), Open Plaza (Clips 9–11).

### 4.2 Leakage-Safe Clip Partitioning
To guarantee zero cross-window temporal leakage:
- **Training Set (4,290 frames / 55%):** Clips `[1, 3, 5, 7, 8, 11]` (Lawn, Indoor, Plaza)
- **Validation Set (1,337 frames / 17%):** Clips `[4, 9]` (Indoor, Plaza)
- **Held-Out Test Set (2,112 frames / 27%):** Clips `[2, 6, 10]` (Lawn, Indoor, Plaza)

*Clips 5 and 6 exhibit ambiguous visual onsets and were marked as `unresolved` (label = -1), excluding them from supervised training labels to prevent noisy gradients.*

### 4.3 Validation Threshold Selection
The decision threshold was tuned strictly on the Validation Set to maximize the $F_1$-score on the Precision-Recall curve:
$$\theta^* = \arg\max_{\theta} F_1(\theta) = 0.9354$$

---

## 5. Experimental Results

The frozen model and optimal threshold ($\theta^* = 0.9354$) were evaluated on the held-out test clips (`Clips 2 and 10`):

### 5.1 Test Confusion Matrix
$$\begin{pmatrix} \text{True Negatives (TN): } 245 & \text{False Positives (FP): } 8 \\ \text{False Negatives (FN): } \mathbf{0} & \text{True Positives (TP): } 37 \end{pmatrix}$$

### 5.2 Performance Metrics
- **Accuracy:** `97.24%`
- **Abnormal Recall:** `1.000` (100% of panic dispersals detected; zero missed events)
- **Abnormal Precision:** `0.822`
- **Abnormal F1-Score:** `0.902`
- **Area Under PR Curve (PR-AUC):** `0.9804`
- **Area Under ROC Curve (ROC-AUC):** `0.9969`

---

## 6. Alert Persistence & Debounce State Machine

To eliminate transient false alarms caused by temporary tracking anomalies, UrbanPulse incorporates a bi-directional persistence state machine:
- **Raise Condition:** Requires $K_{\text{raise}} = 3$ consecutive sliding windows ($\approx 0.5\text{s}$) with $P \ge \theta^*$ before transitioning to active alert status.
- **Clear Condition:** Requires $K_{\text{clear}} = 3$ consecutive windows with $P < \theta^*$ before resolving the alert and emitting an `AlertEvent` record.
- **Calibrated Nomenclature:** Alerts are designated **"Potentially Abnormal Movement"** with operator status **"Pending Review"**, maintaining responsible AI principles.
- **Crowd Density Decoupling:** Static crowd density (headcount) is assessed independently from motion anomaly scores. High crowd volume does not trigger alerts unless kinematic dispersion is observed.

---

## 7. Streamlit Dashboard Implementation

The user interface was built using Streamlit and Plotly, comprising 5 operational modules:
1. **Overview Bar:** Displays video duration, active headcount, peak crowd count, average crowd count, movement status, and instantaneous anomaly score.
2. **CCTV Analysis Viewport:** Video player rendering annotated bounding boxes, tracking IDs, and color-coded alert overlays.
3. **Crowd Analytics:** Interactive Plotly charts for crowd count over time, velocity profiles (average, median, peak), and anomaly probability curves with shaded alert bands.
4. **Event Timeline:** Auditing table listing alert intervals (`start_time` – `end_time` in MM:SS, duration, peak score, event type, review status).
5. **Reports & Exports:** One-click downloads for Telemetry CSV, Event Log CSV, Analysis Summary JSON, and Annotated Video MP4.

---

## 8. Limitations & Future Directions

1. **Camera Extrinsics:** Velocity is currently computed in image space (pixels/sec). Perspective distortion causes distant persons to exhibit lower pixel velocities than foreground individuals. Perspective transformation or homography calibration would improve metric fidelity.
2. **Crowd Occlusion:** Under extremely dense crowd crushing conditions, individual bounding boxes merge. Integrating density heatmaps (e.g., CSRNet or DM-Count) would provide complementary density tracking.
3. **Multi-Camera Association:** Current tracking is single-camera. Cross-camera re-identification would enable tracking crowd dispersal across multi-corridor transit environments.

---

## 9. Conclusion

UrbanPulse successfully demonstrates that combining pretrained lightweight spatial detectors (YOLO11n), robust multi-object tracking (ByteTrack), circular directional kinematics, and a compact recurrent sequence model (LSTM) produces an accurate, real-time capable crowd anomaly detection system. Evaluated strictly without temporal leakage, the system achieves 100% recall on abnormal crowd dispersal events while maintaining high precision and low computational overhead suitable for standard CPU execution.
