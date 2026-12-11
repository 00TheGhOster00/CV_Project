# Project Documentation: Touchless HCI Studio
## Vision-Based Hand Gesture Recognition for Human-Computer Interaction

---

## 1. Project Overview
**Touchless HCI Studio** is a real-time, vision-based Human-Computer Interaction (HCI) desktop application built in Python. It transforms a standard laptop webcam into a multi-mode, contactless control interface using a two-stage Computer Vision and Machine Learning pipeline:
1. **Hand Detection & 21-Landmark Extraction** via **MediaPipe HandLandmarker**.
2. **Geometric Normalization & Gesture Classification** using an **MLP Neural Network** benchmarked against **SVM (RBF)** and **Random Forest**.

Unlike basic single-gesture demos, the system introduces **Bimanual Role Separation**, **Dynamic Trajectory Swipes & Two-Hand Zoom**, a **Floating Transparent Radial Command Wheel**, a **Wake/Sleep Safety Clutch**, **Air Canvas Drawing**, and a **Live Custom Gesture Recorder**.

---

## 2. System Architecture

```
Webcam Frame (BGR, Mirrored)
        │
        ▼
[Stage 1] MediaPipe HandLandmarker (BlazePalm + 21-Keypoint Regression)
        │  Outputs 21 (x, y, z) landmarks per hand (up to 2 hands)
        ▼
[Stage 2] Preprocessing & Feature Engineering (42-D Vector)
        │  • Wrist-Relative Translation Invariance: P_i - P_0
        │  • Max-Norm Scale Invariance: P' / max(|P'|)
        ▼
┌───────────────────────────────┬────────────────────────────────┐
│ Static Gesture Classifier     │ Dynamic Trajectory Tracker     │
│ (StandardScaler + MLP / SVM / │ (12-Frame Sliding Window)      │
│  Random Forest)               │ • Swipe Left/Right/Up/Down     │
│ • 8 Core HCI Gestures         │ • Two-Hand Zoom In / Out       │
└───────────────┬───────────────┴────────────────┬───────────────┘
                └───────────────┬────────────────┘
                                ▼
[Stage 3] Creative HCI Engine & Safety Layer
   • Bimanual Mode Selector (Left Hand) + Action Executor (Right Hand)
   • Wake/Sleep Clutch + Hold-to-Confirm Ring
   • EMA Cursor Smoothing (alpha = 0.28)
   • Modes: Presentation | Virtual Mouse | Media & Volume | Air Canvas | Radial HUD
```

---

## 3. Dataset & Preprocessing

### 3.1 Hand Landmark Representation
MediaPipe extracts **21 anatomical hand landmarks** (Index `0` = Wrist, `1–4` = Thumb, `5–8` = Index, `9–12` = Middle, `13–16` = Ring, `17–20` = Pinky).

### 3.2 Normalization Mathematics
To ensure predictions are independent of hand position on screen and distance from the camera:
1. **Translation Invariance:** Subtract wrist coordinates $(x_0, y_0)$ from all 21 points:
   $$x'_i = x_i - x_0, \quad y'_i = y_i - y_0$$
2. **Scale Invariance:** Flatten into a 42-D vector $\mathbf{v} \in \mathbb{R}^{42}$ and divide by the maximum absolute value:
   $$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\max(|\mathbf{v}|)}$$

### 3.3 Core Gesture Classes (8 Classes)
| Gesture | Finger State | Primary HCI Role |
|---|---|---|
| `open_palm` | All 5 extended | Wake System / Radial Menu / Clear Canvas (Hold) |
| `fist` | All 5 curled | Sleep Safety Clutch (Hold) |
| `point` | Index extended | Virtual Mouse Cursor / Air Canvas Stroke / Next Slide |
| `peace` | Index + Middle extended | Virtual Mouse Mode / Right Click / Previous Slide |
| `pinch` | Thumb + Index touching | Left Click / Color Switch / Continuous Volume |
| `thumbs_up` | Thumb up, 4 curled | Media Mode / Play-Pause Toggle |
| `three` | Index + Middle + Ring | Presentation Mode Selector |
| `rock` | Index + Pinky extended | Air Canvas Mode Selector |

### 3.4 Data Augmentation (Leakage-Free)
The dataset (`data/gestures.csv`) is split **80% Train / 20% Stratified Test** *before* augmentation:
- **Horizontal Mirroring:** Negates all $x$-coordinates (`v[0::2] *= -1`) to generalize across left and right hands.
- **Gaussian & Scale Jitter:** Adds subtle noise ($\sigma = 0.015$) and scale perturbation ($\pm 4\%$) to the training split only.

---

## 4. Machine Learning Models & Evaluation

Three classifiers wrapped in a `StandardScaler` pipeline are trained and benchmarked in `core/gesture_classifier.py`:
1. **MLP Neural Network (`MLPClassifier`):** Two hidden layers `(128, 64)` with early stopping.
2. **Support Vector Machine (`CalibratedClassifierCV(SVC(kernel='rbf'))`):** RBF kernel margin separator with probability calibration.
3. **Random Forest (`RandomForestClassifier`):** Ensemble of 150 decision trees.

Generated evaluation artifacts inside `Source_Code/models/` (1,600 raw 42-D multi-posture samples; 3,840 augmented training samples; 320 held-out stratified test samples):

| Classifier | Accuracy | Precision | Recall | Macro F1 | Inference Latency |
|---|---|---|---|---|---|
| **MLP Neural Net (Selected)** | **95.31%** | **95.34%** | **95.31%** | **95.28%** | **0.0056 ms/sample** |
| **Random Forest** | 93.44% | 93.64% | 93.44% | 93.42% | 0.0499 ms/sample |
| **SVM (RBF Kernel)** | 93.13% | 93.25% | 93.12% | 93.10% | 0.1248 ms/sample |

- `model_comparison.png` — Side-by-side Accuracy and Macro-F1 bar chart.
- `confusion_matrix.png` — Per-class prediction heatmap on the held-out test split.
- `evaluation_metrics.json` — Full quantitative metrics including inference latency (`ms/sample`).
- Exported formatted reports: `Documentation/Project_Documentation.pdf` and `Documentation/Project_Documentation.docx`.

---

## 5. Creative HCI Modes & Engineering Safeguards
1. **Bimanual Role Separation:** When two hands are visible, the **Left Hand** selects the active workspace mode (`Presentation`, `Mouse`, `Media`, `Air Canvas`, `Radial Menu`) while the **Right Hand** performs the action.
2. **Floating Transparent Radial Command Wheel:** Always-on-top PySide6 translucent HUD with 6 sectors (`Screenshot`, `Mute Audio`, `Switch App`, `Play / Pause`, `Clear Canvas`, `Sleep Clutch`) triggered by pointing and holding.
3. **EMA Cursor Smoothing:** Smooths index fingertip coordinates using Exponential Moving Average ($\alpha = 0.28$) mapped from active camera region `[0.18, 0.82]` to full monitor resolution.
4. **Wake/Sleep Clutch & Hold-to-Confirm:** Prevents unintended OS triggers while speaking during live demonstrations.
5. **Live Custom Gesture Studio:** Users can capture 60 new webcam samples per gesture and retrain all three models directly inside the GUI.

---

## 6. How to Run & Test
```bash
cd Touchless_HCI/Source_Code
pip install -r requirements.txt
python app.py
```
Run automated tests:
```bash
python -m unittest tests/test_pipeline.py -v
```
