# Touchless HCI Studio — Vision-Based Hand Gesture Recognition

A creative, real-time **Human-Computer Interaction (HCI)** desktop studio built with **MediaPipe HandLandmarker**, **Scikit-Learn (MLP / SVM / Random Forest)**, **OpenCV**, and **PySide6**.

## Key Features
1. **Two-Stage Vision + ML Pipeline:**
   - **Stage 1 (Detection & Keypoints):** MediaPipe `HandLandmarker` detects up to 2 hands and extracts 21 3D hand landmarks per hand in real time.
   - **Stage 2 (Normalization & Classification):** Converts landmarks into a 42-D **translation- and scale-invariant** feature vector, classified by an **MLP Neural Network** (benchmarked against **SVM** and **Random Forest**).
2. **Bimanual Role Separation (2-Hand Interaction):**
   - **Left Hand** acts as the **Mode Selector** (`Three` = Presentation, `Peace` = Virtual Mouse, `Thumbs Up` = Media & Volume, `Rock` = Air Canvas, `Open Palm` = Floating Radial Menu).
   - **Right Hand** executes commands in the active mode (single-hand fallback is also supported via UI buttons).
3. **Safety Clutch & Hold-to-Confirm:**
   - Hold `Fist` to engage **Sleep Clutch** (safe during conversations/presentations); hold `Open Palm` to **Wake Up**.
   - Critical actions require a brief hold ring to prevent accidental triggers.
4. **Floating Transparent Radial Command Wheel:**
   - Always-on-top PySide6 transparent HUD wheel for quick OS actions (`Screenshot`, `Mute Audio`, `Switch App`, `Play/Pause`, `Clear Canvas`, `Sleep`).
5. **Dynamic Trajectory Gestures:**
   - Sliding-window motion tracker detects **Swipe Left / Right / Up / Down** and **Two-Hand Zoom In / Out**.
6. **Live Custom Gesture Studio:**
   - Record new gestures or calibrate existing ones directly from your webcam, auto-mirror samples for both hands, and retrain all 3 models with updated accuracy & confusion matrix plots.

## Folder Structure
```
Touchless_HCI/
├── Source_Code/
│   ├── app.py                   # Desktop application entry point
│   ├── train_models.py          # CLI training & benchmark script
│   ├── requirements.txt         # Python dependencies
│   ├── assets/
│   │   └── hand_landmarker.task # Official MediaPipe HandLandmarker model
│   ├── core/
│   │   ├── hand_tracker.py      # MediaPipe Tasks API wrapper + HUD skeleton renderer
│   │   ├── features.py          # 42-D landmark normalization, mirroring & geometry
│   │   ├── dataset_bootstrap.py # Baseline 8-gesture dataset generator
│   │   ├── gesture_classifier.py# MLP / SVM / Random Forest trainer & plots
│   │   ├── dynamic_gestures.py  # Sliding-window swipe & two-hand zoom detector
│   │   └── hci_controller.py    # Bimanual HCI engine, EMA mouse & Air Canvas
│   ├── ui/
│   │   ├── main_window.py       # PySide6 dark studio interface
│   │   └── radial_overlay.py    # Transparent floating radial command wheel
│   ├── data/gestures.csv        # Landmark dataset
│   ├── models/                  # Trained .joblib pipeline & evaluation PNG charts
│   └── tests/test_pipeline.py   # Automated unit & integration tests
├── Documentation/               # Project documentation & defense Q&A study guide
├── Demo/                        # Place recorded demo video here
├── Paper/                       # Place selected IEEE/MDPI/ScienceDirect paper PDF
└── Presentation/                # Place 11-slide PowerPoint presentation
```

## How to Run

### Quick Launch (Linux — Preconfigured Python 3.12 `.venv`)
```bash
cd Touchless_HCI/Source_Code
chmod +x run.sh
./run.sh
```

### Fresh Setup (with `uv` or `pip`)
```bash
cd Touchless_HCI/Source_Code
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

To retrain models and regenerate evaluation charts from CLI:
```bash
.venv/bin/python train_models.py
```

To run automated unit & integration tests:
```bash
.venv/bin/python -m unittest discover -s tests -v
```
