# PowerPoint Presentation Outline (Exact 11-Section Order)

> **Instructions from assignment screenshot:**  
> Find a related research paper from a reliable source (IEEE, Elsevier, ACM, Springer Nature, ScienceDirect, MDPI, or Wiley) via Google Scholar or EKB, and prepare a PowerPoint presentation on the selected paper in this exact order:

## Suggested Matching Open-Access Papers (MDPI — Free PDF Download!)
1. **Dynamic Hand Gesture Recognition Using MediaPipe and Transformers** (MDPI, 2025) — Directly focuses on HCI commands (scrolling, clicking, zooming, swiping, presentation control) using MediaPipe 21 landmarks.
2. **Real-Time Hand Gesture Monitoring Model Based on MediaPipe's Registerable System** (MDPI, 2024) — Matches our Custom Gesture Studio / registerable gestures concept.

*(Search the exact title on Google Scholar or mdpi.com, download the PDF, save it inside `Paper/`, and fill in the paper's exact figures/metrics into slides 5–9 below alongside our project comparison!)*

---

## Slide-by-Slide Content Blueprint

### Slide 1: Cover Page
- **Title:** Vision-Based Hand Gesture Recognition for Human-Computer Interaction
- **Selected Paper Title & Authors / Journal (Year)**
- **Team Members:** Names & Student IDs
- **Course / Instructor / Date**

### Slide 2: Introduction
- What is Vision-Based HCI and why contactless interaction matters (presentations, sterile medical environments, accessibility, smart workspaces).
- Why RGB webcam + Landmark extraction is superior to expensive depth sensors (Kinect/Leap Motion) or wearable gloves.

### Slide 3: Problem Statement
- Raw image CNNs suffer from background clutter, lighting shifts, and high GPU cost.
- Traditional single-hand gesture systems suffer from **command ambiguity** and **accidental triggers** ("Midas Touch" problem).

### Slide 4: Research Objectives
- Build a real-time, CPU-friendly hand gesture recognition pipeline using 21 anatomical landmarks.
- Achieve translation and scale invariance via geometric normalization.
- Enable intuitive HCI control (Presentation, Mouse, Media, Air Canvas, Radial HUD) with safety clutches and customizable gestures.

### Slide 5: Related Work
- Summarize 3–4 prior approaches from the selected paper (e.g., Silhouette/Skin-color segmentation, 2D-CNN on raw frames, Depth-camera sensors, MediaPipe + LSTM/Transformer/MLP).
- Highlight the gap: need for lightweight, high-accuracy, low-latency CPU inference.

### Slide 6: Proposed Methodology
- End-to-end pipeline diagram:
  1. Webcam Frame -> **MediaPipe HandLandmarker** (BlazePalm + 21 Keypoints).
  2. **Wrist-Relative & Max-Norm Preprocessing** -> 42-D invariant vector.
  3. **Classifier Comparison** (`MLP Neural Net`, `SVM (RBF)`, `Random Forest`) + Sliding-Window Dynamic Tracker.
  4. **Bimanual HCI Engine** + EMA Smoothing + Hold-to-Confirm Clutch.

### Slide 7: Dataset Description
- **Paper's Dataset:** (Mention sample count, number of classes, subjects from the chosen PDF).
- **Our Project Dataset (`gestures.csv`):** 8 core HCI classes (`open_palm`, `fist`, `point`, `peace`, `pinch`, `thumbs_up`, `three`, `rock`), 960 baseline samples + live webcam custom recording + leakage-free 80/20 split + mirror & Gaussian noise augmentation (2,304 augmented training samples).

### Slide 8: Implementation
- Tech Stack: Python 3.13, MediaPipe Tasks API (`hand_landmarker.task`), Scikit-Learn, OpenCV, PyAutoGUI, PySide6 Dark Studio + Transparent Radial Overlay.
- Include screenshots of the running **Touchless HCI Studio** app (Live Workspace, Custom Gesture Studio, Radial Wheel).

### Slide 9: Results and Discussion
- **Paper's Results:** Key accuracy/latency numbers reported in the selected paper.
- **Our Benchmark Results:** Insert `Source_Code/models/model_comparison.png` and `Source_Code/models/confusion_matrix.png`.
- Discuss inference speed (`0.0057 ms/sample` for MLP vs `0.0563 ms` for SVM vs `0.0957 ms` for Random Forest) and real-time webcam FPS.

### Slide 10: Conclusion
- Summary of achievements: robust real-time touchless HCI without specialized hardware, strong accuracy, bimanual control, and live custom gesture registration.
- Limitations & Future Work: extreme low-light/occlusion handling, dynamic sign-language sequences via LSTM/Transformers.

### Slide 11: References
- Full IEEE/APA citation of the selected paper.
- MediaPipe Hands / BlazePalm paper (Zhang et al., Google Research).
- Scikit-Learn & OpenCV documentation references.
