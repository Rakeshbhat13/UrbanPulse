# UrbanPulse — Academic Defense & Viva Q&A Guide 🎓

This guide prepares you for questions from professors, project guides, and external examiners during your **Neural Networks and Deep Learning (NNDL)** project evaluation.

---

### 1. General & Architecture Questions

#### Q1: What is UrbanPulse and what problem does it solve?
> **Answer:** UrbanPulse is an AI-powered crowd safety monitoring system. It detects macroscopic abnormal crowd movements (such as sudden panic dispersals, stampedes, and rapid evacuations) from CCTV video footage. It automates surveillance to assist human operators in detecting potential crowd disasters before they escalate.

#### Q2: Walk us through the end-to-end pipeline.
> **Answer:** The pipeline consists of 5 modular stages:
> 1. **Detection:** Pretrained YOLO11n detects persons (Class 0) in each frame.
> 2. **Tracking:** ByteTrack associates bounding boxes across frames using Kalman filtering and Hungarian assignment (`lapx`), maintaining persistent IDs.
> 3. **Feature Extraction:** Computes a 10-dimensional feature vector per frame (headcount, velocity statistics, circular direction, and count deltas).
> 4. **Sequence Classification:** A compact LSTM model classifies 30-frame temporal windows into Normal or Potentially Abnormal movement.
> 5. **Debounce Alerting & UI:** A 3-window persistence state machine filters momentary spikes and displays real-time analytics on a Streamlit dashboard.

#### Q3: Why did you use a pretrained YOLO11n rather than training your own detector?
> **Answer:** YOLO11n is already pretrained on COCO with hundreds of thousands of diverse human instances under various lighting conditions, poses, and scales. Training a detector from scratch on a small dataset like UMN (only 11 clips) would lead to severe overfitting and poor generalization. YOLO11n is also extremely lightweight (~5.4 MB) and runs at ~20 FPS on a standard laptop CPU.

---

### 2. Computer Vision & Feature Engineering Questions

#### Q4: Why is speed measured in pixels per second instead of meters per second?
> **Answer:** Without multi-planar camera calibration (knowing camera height, focal length, tilt angle, and ground plane homography), converting 2D image displacement into real-world 3D metric units ($\text{m/s}$) would be physically inaccurate and scientifically dishonest. We strictly report pixel velocity ($px/s = \Delta \text{distance} \times \text{FPS}$) to maintain academic integrity.

#### Q5: How do you handle occlusions and broken tracks?
> **Answer:** In `src/video_features.py`, we compute `frame_gap = frame_t - frame_{t-1}` per track. If `frame_gap > 1` (meaning the person was occluded or left and re-entered), displacement is set to `NaN` instead of computing an artificial teleportation velocity spike. Furthermore, tracking is isolated by `(clip_id, person_id)` to prevent cross-person or cross-clip differencing.

#### Q6: Why do you decompose direction into sine and cosine rather than using angular degrees?
> **Answer:** Standard arithmetic averaging fails on circular data due to the $180^\circ / -180^\circ$ discontinuity (e.g., $+179^\circ$ and $-179^\circ$ average to $0^\circ$, pointing right instead of left). By converting to $\sin(\theta)$ and $\cos(\theta)$, we compute the mean resultant vector length $R = \sqrt{\bar{\sin}^2 + \bar{\cos}^2} \in [0, 1]$ (flow consistency) and circular variance $1 - R$ (direction variation), which correctly quantifies crowd scattering.

---

### 3. Deep Learning & Experimental Methodology Questions

#### Q7: How did you prevent data leakage during train/val/test splitting?
> **Answer:** In video processing, consecutive frames have near-identical features. Splitting frames randomly would cause extreme data leakage, leading to artificially inflated test scores. We split data strictly at the **entire video clip level**:
> - **Train (55%):** Clips 1, 3, 5, 7, 8, 11
> - **Validation (17%):** Clips 4, 9 (used exclusively for threshold tuning)
> - **Held-Out Test (27%):** Clips 2, 6, 10 (used exclusively for final unbiased evaluation)
> All three physical scenes (Lawn, Indoor, Plaza) are represented in both train and test.

#### Q8: Why were Clips 5 and 6 marked as "unresolved" and excluded from training labels?
> **Answer:** In Clips 5 and 6 (Indoor corridor), visual inspection shows ambiguous, non-isolated transitions without a clear demarcation between calm walking and panic running. In strict compliance with research ethics (*"do not guess event labels or use model predictions as ground truth"*), we masked them with `label = -1`, excluding them from supervised loss calculation.

#### Q9: What is the LSTM architecture and why did you choose it?
> **Answer:** 
> - Input: `(30, 10)` (30 frames $\approx$ 1 second history, 10 features, stride 5).
> - `LSTM(32, recurrent_dropout=0.2)`
> - `Dense(16, ReLU)`
> - `Dropout(0.2)`
> - `Dense(1, Sigmoid)`
> A compact recurrent model was chosen because crowd dynamics over 1 second are effectively captured with low parameter complexity, preventing overfitting and enabling low-latency CPU inference.

#### Q10: How did you address class imbalance?
> **Answer:** Normal crowd movement heavily outnumbers panic events in surveillance footage (~84% normal vs 16% abnormal). We applied inverse-frequency class weights during training:
> - Normal weight: $w_0 = 0.628$
> - Abnormal weight: $w_1 = 2.453$
> This penalized missed abnormal events 4× more heavily than false alarms.

---

### 4. Alert Logic, Results & System Operation

#### Q11: What were your final evaluation metrics on the held-out test set?
> **Answer:**
> - **Accuracy:** 97.24%
> - **Abnormal Recall:** 1.000 (37/37 abnormal windows detected; 0 false negatives)
> - **Abnormal Precision:** 0.822 (8 false positives, 245 true negatives)
> - **F1-Score:** 0.902
> - **PR-AUC:** 0.9804 | **ROC-AUC:** 0.9969

#### Q12: How does the debounce/persistence mechanism work?
> **Answer:** A single high score could be a person tripping or a temporary tracking glitch. Our bi-directional state machine requires:
> - **Raise:** 3 consecutive positive windows above threshold before an alert is raised.
> - **Clear:** 3 consecutive negative windows below threshold before an alert is cleared.
> This eliminates momentary alarm chatter while ensuring persistent anomalies are tracked.

#### Q13: Does high crowd count automatically trigger an alert?
> **Answer:** No. We explicitly decouple crowd headcount from movement anomaly detection. Headcount is categorized separately as crowd density (`LOW`, `MODERATE`, `HIGH`). A dense crowd standing still or walking calmly will never trigger an anomaly alert unless rapid velocity surges or directional divergence are observed.

#### Q14: Why do you label events as "Potentially Abnormal Movement" rather than "Emergency"?
> **Answer:** As an academic computer vision prototype, the system detects statistical anomalies in macroscopic motion patterns. Labeling an alert as a confirmed emergency would be an overclaim. Using "Potentially Abnormal Movement" with a review status of "Pending Review" respects human-in-the-loop decision-making in safety-critical domains.
