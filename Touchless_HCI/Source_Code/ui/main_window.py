"""Main PySide6 Desktop Studio Window for Vision-Based Hand Gesture Recognition HCI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.gesture_classifier import (
    GestureClassifier,
    append_samples_to_csv,
    get_dataset_summary,
)
from core.hand_tracker import DetectedHand, HandTracker
from core.hci_controller import HCIController, MODES
from ui.radial_overlay import RadialOverlayWindow


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    border-color: #38bdf8;
    background-color: #1e3a5f;
}
QPushButton#ActiveMode {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#PrimaryBtn {
    background-color: #0ea5e9;
    border-color: #38bdf8;
    color: #082f49;
}
QPushButton#PrimaryBtn:hover {
    background-color: #38bdf8;
}
QPushButton#DangerBtn {
    background-color: #7f1d1d;
    border-color: #ef4444;
    color: #fecaca;
}
QLineEdit {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 10px;
    color: #f8fafc;
}
QLineEdit:focus {
    border-color: #38bdf8;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 10px;
    background-color: #0f172a;
}
QTabBar::tab {
    background-color: #111827;
    color: #94a3b8;
    padding: 9px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
}
QTableWidget {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    gridline-color: #1e293b;
    border-radius: 8px;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 6px;
    border: none;
    font-weight: 600;
}
QProgressBar {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #34d399;
    border-radius: 5px;
}
"""


class RetrainWorker(QThread):
    """Background thread for training & benchmarking MLP, SVM, and Random Forest."""

    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, classifier: GestureClassifier) -> None:
        super().__init__()
        self.classifier = classifier

    def run(self) -> None:
        try:
            summary = self.classifier.retrain()
            self.finished_ok.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main Desktop Application for Touchless HCI."""

    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self.base_dir = base_dir
        self.csv_path = base_dir / "data" / "gestures.csv"
        self.models_dir = base_dir / "models"
        self.model_task_path = base_dir / "assets" / "hand_landmarker.task"

        self.setWindowTitle("Touchless HCI Studio — Vision-Based Hand Gesture Recognition")
        self.resize(1240, 780)
        self.setStyleSheet(DARK_STYLESHEET)

        # Core CV + ML + HCI modules
        self.classifier = GestureClassifier(self.csv_path, self.models_dir)
        self.hci = HCIController(execute_os_actions=True)
        self.tracker: Optional[HandTracker] = None
        self._init_tracker()

        # Camera state
        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_running: bool = False
        self._fps_timer = time.monotonic()
        self._fps_count = 0
        self._current_fps = 0.0

        # Custom gesture recording state
        self._recording_label: str = ""
        self._recording_target: int = 60
        self._recorded_vectors: List[np.ndarray] = []
        self._retrain_worker: Optional[RetrainWorker] = None

        # Transparent floating radial overlay
        self.radial_overlay = RadialOverlayWindow()

        # UI setup
        self._mode_buttons: Dict[str, QPushButton] = {}
        self._build_ui()
        self._refresh_evaluation_views()

        # Frame loop timer (~30 FPS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._process_tick)
        self._start_camera()

    def _init_tracker(self) -> None:
        try:
            self.tracker = HandTracker(self.model_task_path, max_num_hands=2)
        except Exception as exc:
            QMessageBox.critical(self, "MediaPipe Init Error", str(exc))

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # Header Bar
        header = QFrame()
        header.setObjectName("Card")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)

        title_box = QVBoxLayout()
        title_lbl = QLabel("Touchless HCI Studio")
        title_lbl.setStyleSheet("font-size: 18px; font-weight: 700; color: #f8fafc;")
        sub_lbl = QLabel(
            f"MediaPipe 21-Landmark Pipeline  •  Active Classifier: {self.classifier.model_name}"
        )
        sub_lbl.setStyleSheet("font-size: 12px; color: #94a3b8;")
        self.header_sub_lbl = sub_lbl
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)
        h_layout.addLayout(title_box)
        h_layout.addStretch()

        self.os_toggle = QCheckBox("Live OS Control (PyAutoGUI)")
        self.os_toggle.setChecked(True)
        self.os_toggle.toggled.connect(self._on_os_toggle)
        h_layout.addWidget(self.os_toggle)

        self.wake_btn = QPushButton("Status: AWAKE")
        self.wake_btn.setStyleSheet(
            "background-color: #065f46; border-color: #34d399; color: #ecfdf5;"
        )
        self.wake_btn.clicked.connect(self._toggle_wake)
        h_layout.addWidget(self.wake_btn)

        self.cam_selector = QComboBox()
        self.cam_selector.setMinimumWidth(175)
        self.cam_selector.setToolTip("Select Webcam (e.g. Iriun Webcam or built-in camera)")
        self.cam_selector.currentIndexChanged.connect(self._on_camera_selected)
        h_layout.addWidget(self.cam_selector)

        self.cam_btn = QPushButton("Stop Camera")
        self.cam_btn.clicked.connect(self._toggle_camera)
        h_layout.addWidget(self.cam_btn)

        root.addWidget(header)

        # Main Tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_workspace_tab(), "Live HCI Workspace")
        self.tabs.addTab(self._build_recorder_tab(), "Custom Gesture Studio")
        self.tabs.addTab(self._build_eval_tab(), "Model Benchmark & Charts")

    def _build_workspace_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        # Left: Video Feed + Status Strip
        left_col = QVBoxLayout()
        video_card = QFrame()
        video_card.setObjectName("Card")
        v_layout = QVBoxLayout(video_card)

        self.video_label = QLabel("Starting webcam...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(680, 460)
        self.video_label.setStyleSheet(
            "background-color: #020617; border-radius: 8px; color: #64748b; font-size: 14px;"
        )
        v_layout.addWidget(self.video_label, 1)

        hud_row = QHBoxLayout()
        self.action_lbl = QLabel("Last Action: System Ready")
        self.action_lbl.setStyleSheet("font-weight: 600; color: #38bdf8;")
        self.fps_lbl = QLabel("FPS: --")
        self.fps_lbl.setStyleSheet("color: #94a3b8; font-family: Consolas;")
        hud_row.addWidget(self.action_lbl, 1)
        hud_row.addWidget(self.fps_lbl)
        v_layout.addLayout(hud_row)

        self.hold_bar = QProgressBar()
        self.hold_bar.setRange(0, 100)
        self.hold_bar.setValue(0)
        self.hold_bar.setFormat("Hold-to-Confirm: Idle")
        v_layout.addWidget(self.hold_bar)

        left_col.addWidget(video_card, 1)
        layout.addLayout(left_col, 3)

        # Right: Modes & Bimanual Cheatsheet
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_card.setMinimumWidth(340)
        right_card.setMaximumWidth(390)
        r_layout = QVBoxLayout(right_card)
        r_layout.setSpacing(10)

        mode_title = QLabel("HCI Modes (Click or Use Left Hand)")
        mode_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #f8fafc;")
        r_layout.addWidget(mode_title)

        mode_descriptions = {
            "PRESENTATION": "Presentation  (Left: Three)",
            "MOUSE": "Virtual Mouse  (Left: Peace)",
            "MEDIA": "Media & Volume  (Left: Thumbs Up)",
            "AIR_CANVAS": "Air Canvas Draw  (Left: Rock)",
            "RADIAL_MENU": "Radial HUD Wheel  (Left: Open Palm)",
        }
        for m in MODES:
            btn = QPushButton(mode_descriptions[m])
            btn.clicked.connect(lambda checked=False, mode=m: self._select_mode(mode))
            self._mode_buttons[m] = btn
            r_layout.addWidget(btn)

        self._update_mode_buttons()

        clear_btn = QPushButton("Clear Air Canvas")
        clear_btn.clicked.connect(self.hci.clear_canvas)
        r_layout.addWidget(clear_btn)

        # Telemetry Card
        tel_box = QFrame()
        tel_box.setStyleSheet("background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px;")
        t_layout = QVBoxLayout(tel_box)
        self.hand_telemetry_lbl = QLabel("Hands Detected: 0")
        self.dynamic_lbl = QLabel("Dynamic Event: None")
        self.dynamic_lbl.setStyleSheet("color: #34d399;")
        t_layout.addWidget(self.hand_telemetry_lbl)
        t_layout.addWidget(self.dynamic_lbl)
        r_layout.addWidget(tel_box)

        # Quick Bimanual Cheatsheet
        guide = QLabel(
            "<b>Bimanual & Single-Hand Guide:</b><br>"
            "• <b>Sleep/Wake Clutch:</b> Hold <i>Fist</i> to Sleep, <i>Open Palm</i> to Wake<br>"
            "• <b>Presentation:</b> Swipe Left/Right or hold <i>Point / Peace</i><br>"
            "• <b>Virtual Mouse:</b> Point index to move, <i>Pinch</i> to Click<br>"
            "• <b>Air Canvas:</b> <i>Point</i> draws, <i>Pinch</i> changes color, hold <i>Palm</i> clears<br>"
            "• <b>Two-Hand Zoom:</b> Move both palms apart / together"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("font-size: 12px; color: #94a3b8; line-height: 1.4;")
        r_layout.addWidget(guide)
        r_layout.addStretch()

        layout.addWidget(right_card, 1)
        return tab

    def _build_recorder_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        left = QFrame()
        left.setObjectName("Card")
        l_layout = QVBoxLayout(left)
        l_layout.setSpacing(10)

        lbl = QLabel("Live Custom Gesture Recorder")
        lbl.setStyleSheet("font-size: 15px; font-weight: 700;")
        l_layout.addWidget(lbl)

        desc = QLabel(
            "Record real webcam samples for an existing gesture (to calibrate to your hand) "
            "or invent a brand-new custom gesture. Samples are automatically mirrored for both hands "
            "and saved to data/gestures.csv."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #94a3b8;")
        l_layout.addWidget(desc)

        form_row = QHBoxLayout()
        self.gesture_name_input = QLineEdit()
        self.gesture_name_input.setPlaceholderText("e.g., call_me, ok_sign, open_palm...")
        form_row.addWidget(self.gesture_name_input, 1)

        self.record_btn = QPushButton("Record 60 Samples")
        self.record_btn.setObjectName("PrimaryBtn")
        self.record_btn.clicked.connect(self._start_recording)
        form_row.addWidget(self.record_btn)
        l_layout.addLayout(form_row)

        self.record_progress = QProgressBar()
        self.record_progress.setRange(0, 60)
        self.record_progress.setValue(0)
        self.record_progress.setFormat("Idle — Show your hand clearly in camera")
        l_layout.addWidget(self.record_progress)

        self.retrain_btn = QPushButton("Re-Train & Benchmark All Models (MLP / SVM / RF)")
        self.retrain_btn.clicked.connect(self._trigger_retrain)
        l_layout.addWidget(self.retrain_btn)

        self.retrain_status_lbl = QLabel("")
        self.retrain_status_lbl.setStyleSheet("color: #34d399;")
        l_layout.addWidget(self.retrain_status_lbl)
        l_layout.addStretch()

        right = QFrame()
        right.setObjectName("Card")
        r_layout = QVBoxLayout(right)
        r_title = QLabel("Dataset Class Distribution (gestures.csv)")
        r_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        r_layout.addWidget(r_title)

        self.dataset_table = QTableWidget(0, 2)
        self.dataset_table.setHorizontalHeaderLabels(["Gesture Class", "Sample Count"])
        self.dataset_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        r_layout.addWidget(self.dataset_table)

        layout.addWidget(left, 1)
        layout.addWidget(right, 1)
        return tab

    def _build_eval_tab(self) -> QWidget:
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        top_card = QFrame()
        top_card.setObjectName("Card")
        tc_layout = QVBoxLayout(top_card)

        self.eval_summary_lbl = QLabel("Model Benchmark Summary")
        self.eval_summary_lbl.setStyleSheet("font-size: 15px; font-weight: 700;")
        tc_layout.addWidget(self.eval_summary_lbl)

        self.eval_table = QTableWidget(0, 6)
        self.eval_table.setHorizontalHeaderLabels(
            ["Model", "Accuracy", "Precision", "Recall", "Macro F1", "Infer (ms/sample)"]
        )
        self.eval_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.eval_table.setMinimumHeight(145)
        tc_layout.addWidget(self.eval_table)
        layout.addWidget(top_card)

        charts_grid = QGridLayout()
        self.cmp_chart_lbl = QLabel("Comparison Chart")
        self.cmp_chart_lbl.setAlignment(Qt.AlignCenter)
        self.cm_chart_lbl = QLabel("Confusion Matrix")
        self.cm_chart_lbl.setAlignment(Qt.AlignCenter)
        charts_grid.addWidget(self.cmp_chart_lbl, 0, 0)
        charts_grid.addWidget(self.cm_chart_lbl, 0, 1)
        layout.addLayout(charts_grid)

        scroll.setWidget(content)
        outer = QVBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return tab

    def _discover_cameras(self) -> List[tuple[int, str]]:
        """Scan Linux /dev/video* (or indices 0..5) and return [(index, display_name), ...]."""
        found: List[tuple[int, str]] = []
        v4l_dir = Path("/sys/class/video4linux")
        if v4l_dir.exists():
            indices = []
            for entry in v4l_dir.iterdir():
                if entry.name.startswith("video") and entry.name[5:].isdigit():
                    indices.append(int(entry.name[5:]))
            for idx in sorted(indices):
                name_file = v4l_dir / f"video{idx}" / "name"
                label = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.exists() else f"Camera {idx}"
                found.append((idx, f"{label} (/dev/video{idx})"))
        else:
            for idx in range(6):
                found.append((idx, f"Camera {idx}"))
        return found

    def _populate_camera_selector(self, prefer_iriun: bool = True) -> None:
        prev_idx = self.cam_selector.currentData()
        cams = self._discover_cameras()
        self.cam_selector.blockSignals(True)
        self.cam_selector.clear()
        iriun_row = -1
        prev_row = -1
        for row, (idx, label) in enumerate(cams):
            self.cam_selector.addItem(label, idx)
            if "iriun" in label.lower() and iriun_row == -1:
                iriun_row = row
            if prev_idx is not None and idx == prev_idx:
                prev_row = row
        if prefer_iriun and iriun_row != -1 and prev_idx is None:
            self.cam_selector.setCurrentIndex(iriun_row)
        elif prev_row != -1:
            self.cam_selector.setCurrentIndex(prev_row)
        self.cam_selector.blockSignals(False)

    def _on_camera_selected(self, _row: int) -> None:
        if self.camera_running:
            self._stop_camera("Switching camera...")
            self._start_camera(refresh_list=False)

    def _start_camera(self, refresh_list: bool = True) -> None:
        if refresh_list or self.cam_selector.count() == 0:
            self._populate_camera_selector(prefer_iriun=True)

        selected_idx = self.cam_selector.currentData()
        candidate_indices: List[int] = []
        if isinstance(selected_idx, int):
            candidate_indices.append(selected_idx)
        for i in range(self.cam_selector.count()):
            idx = self.cam_selector.itemData(i)
            if isinstance(idx, int) and idx not in candidate_indices:
                candidate_indices.append(idx)
        if not candidate_indices:
            candidate_indices = [0, 1, 2]

        self.cap = None
        opened_idx = -1
        for cam_idx in candidate_indices:
            candidate = cv2.VideoCapture(cam_idx)
            if candidate.isOpened():
                ok, test_frame = candidate.read()
                if ok and test_frame is not None:
                    self.cap = candidate
                    opened_idx = cam_idx
                    break
                candidate.release()

        if self.cap is None or not self.cap.isOpened():
            self.camera_running = False
            self.cam_btn.setText("Retry Camera")
            self.video_label.setText(
                "No active webcam detected.\n"
                "If using Iriun Webcam, start Iriun on your phone & PC, then click 'Retry Camera'."
            )
            return

        if opened_idx != selected_idx:
            row = self.cam_selector.findData(opened_idx)
            if row != -1:
                self.cam_selector.blockSignals(True)
                self.cam_selector.setCurrentIndex(row)
                self.cam_selector.blockSignals(False)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        self.camera_running = True
        self.cam_btn.setText("Stop Camera")
        self.timer.start(30)

    def _toggle_camera(self) -> None:
        if self.camera_running:
            self.timer.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.camera_running = False
            self.cam_btn.setText("Start Camera")
            self.radial_overlay.hide()
            self.video_label.setText("Camera Paused")
        else:
            self._start_camera()

    def _on_os_toggle(self, checked: bool) -> None:
        self.hci.execute_os_actions = checked

    def _toggle_wake(self) -> None:
        self.hci.set_awake(not self.hci.awake)
        self._sync_wake_button()

    def _sync_wake_button(self) -> None:
        if self.hci.awake:
            self.wake_btn.setText("Status: AWAKE")
            self.wake_btn.setStyleSheet(
                "background-color: #065f46; border-color: #34d399; color: #ecfdf5;"
            )
        else:
            self.wake_btn.setText("Status: SLEEPING")
            self.wake_btn.setStyleSheet(
                "background-color: #78350f; border-color: #f59e0b; color: #fef3c7;"
            )

    def _select_mode(self, mode: str) -> None:
        self.hci.set_mode(mode)
        self._update_mode_buttons()

    def _update_mode_buttons(self) -> None:
        for m, btn in self._mode_buttons.items():
            btn.setObjectName("ActiveMode" if m == self.hci.mode else "")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _start_recording(self) -> None:
        label = self.gesture_name_input.text().strip().lower().replace(" ", "_")
        if not label:
            QMessageBox.warning(self, "Missing Label", "Please enter a gesture name first.")
            return
        if not self.camera_running:
            QMessageBox.warning(self, "Camera Off", "Start the camera to record live samples.")
            return
        self._recording_label = label
        self._recorded_vectors = []
        self.record_progress.setMaximum(self._recording_target)
        self.record_progress.setValue(0)
        self.record_progress.setFormat(f"Recording '{label}'... Hold pose steady (%v/%m)")
        self.record_btn.setEnabled(False)

    def _trigger_retrain(self) -> None:
        if self._retrain_worker is not None and self._retrain_worker.isRunning():
            return
        self.retrain_btn.setEnabled(False)
        self.retrain_status_lbl.setText("Training MLP, SVM, and Random Forest...")
        self._retrain_worker = RetrainWorker(self.classifier)
        self._retrain_worker.finished_ok.connect(self._on_retrain_done)
        self._retrain_worker.failed.connect(self._on_retrain_failed)
        self._retrain_worker.start()

    def _on_retrain_done(self, summary: dict) -> None:
        self.retrain_btn.setEnabled(True)
        best = summary.get("best_model", "Unknown")
        acc = summary.get("models", {}).get(best, {}).get("accuracy", 0.0) * 100
        self.retrain_status_lbl.setText(f"Retrain complete! Best: {best} ({acc:.1f}% test acc)")
        self.header_sub_lbl.setText(
            f"MediaPipe 21-Landmark Pipeline  •  Active Classifier: {self.classifier.model_name}"
        )
        self._refresh_evaluation_views()

    def _on_retrain_failed(self, err: str) -> None:
        self.retrain_btn.setEnabled(True)
        self.retrain_status_lbl.setText(f"Retrain failed: {err}")

    def _refresh_evaluation_views(self) -> None:
        # Dataset summary table
        try:
            counts = get_dataset_summary(self.csv_path)
        except Exception:
            counts = {}

        self.dataset_table.setRowCount(len(counts))
        for r, (cls, cnt) in enumerate(sorted(counts.items())):
            self.dataset_table.setItem(r, 0, QTableWidgetItem(cls))
            self.dataset_table.setItem(r, 1, QTableWidgetItem(str(cnt)))

        # Evaluation benchmark table
        summary = self.classifier.summary or {}
        models = summary.get("models", {})
        best = summary.get("best_model", "")
        self.eval_summary_lbl.setText(
            f"Model Benchmark Summary — Winner: {best}  |  Raw Samples: {summary.get('num_samples_raw', 0)}  "
            f"|  Augmented Train: {summary.get('num_train_augmented', 0)}"
        )

        self.eval_table.setRowCount(len(models))
        for row_idx, (name, metrics) in enumerate(models.items()):
            tag = f"{name} ★" if name == best else name
            vals = [
                tag,
                f"{metrics['accuracy'] * 100:.2f}%",
                f"{metrics['precision_macro'] * 100:.2f}%",
                f"{metrics['recall_macro'] * 100:.2f}%",
                f"{metrics['f1_macro'] * 100:.2f}%",
                f"{metrics['infer_ms_per_sample']:.4f} ms",
            ]
            for col_idx, v in enumerate(vals):
                self.eval_table.setItem(row_idx, col_idx, QTableWidgetItem(v))

        # Load generated PNG plots
        cmp_path = self.models_dir / "model_comparison.png"
        cm_path = self.models_dir / "confusion_matrix.png"
        if cmp_path.exists():
            pix = QPixmap(str(cmp_path)).scaled(520, 340, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.cmp_chart_lbl.setPixmap(pix)
        if cm_path.exists():
            pix = QPixmap(str(cm_path)).scaled(520, 340, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.cm_chart_lbl.setPixmap(pix)

    def _process_tick(self) -> None:
        if not self.cap or not self.camera_running:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return

        # Mirror webcam horizontally so Left/Right match user's physical perspective
        frame = cv2.flip(frame, 1)

        hands: List[DetectedHand] = []
        if self.tracker is not None:
            hands = self.tracker.process_frame(frame)
            for h in hands:
                pred = self.classifier.predict(h.features)
                h.predicted_gesture = pred.label
                h.gesture_confidence = pred.confidence

            # Handle live custom gesture recording
            if self._recording_label and hands:
                self._recorded_vectors.append(hands[0].features)
                count = len(self._recorded_vectors)
                self.record_progress.setValue(count)
                if count >= self._recording_target:
                    added = append_samples_to_csv(
                        self.csv_path, self._recording_label, self._recorded_vectors
                    )
                    finished_lbl = self._recording_label
                    self._recording_label = ""
                    self._recorded_vectors = []
                    self.record_btn.setEnabled(True)
                    self.record_progress.setFormat(
                        f"Saved {added} samples (with mirror) for '{finished_lbl}'!"
                    )
                    self._refresh_evaluation_views()

            self.tracker.draw_hands(frame, hands)

        snapshot = self.hci.process(hands, frame)

        # Draw subtle top HUD banner on frame
        status_text = f"MODE: {snapshot.mode} | {'AWAKE' if snapshot.awake else 'SLEEPING'}"
        cv2.rectangle(frame, (10, 10), (420, 42), (15, 23, 42), -1)
        cv2.putText(
            frame,
            status_text,
            (18, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (56, 189, 248) if snapshot.awake else (245, 158, 11),
            1,
            cv2.LINE_AA,
        )

        # Update PySide6 widgets
        self._update_mode_buttons()
        self._sync_wake_button()
        self.action_lbl.setText(f"Last Action: {snapshot.last_action}")
        self.dynamic_lbl.setText(f"Dynamic Event: {snapshot.last_dynamic or 'None'}")

        if hands:
            summary_txt = " | ".join(
                f"{h.handedness}: {h.predicted_gesture} ({int(h.gesture_confidence * 100)}%)"
                for h in hands
            )
            self.hand_telemetry_lbl.setText(f"Hands ({len(hands)}): {summary_txt}")
        else:
            self.hand_telemetry_lbl.setText("Hands Detected: 0")

        if snapshot.hold_progress > 0.0:
            self.hold_bar.setValue(int(snapshot.hold_progress * 100))
            self.hold_bar.setFormat(f"{snapshot.hold_label} (%p%)")
        else:
            self.hold_bar.setValue(0)
            self.hold_bar.setFormat("Hold-to-Confirm: Idle")

        self.radial_overlay.update_state(
            visible=snapshot.radial_open and snapshot.awake,
            selected_idx=snapshot.radial_selected_idx,
            progress=snapshot.radial_hover_progress,
        )

        # FPS calculation
        self._fps_count += 1
        now = time.monotonic()
        if now - self._fps_timer >= 0.5:
            self._current_fps = self._fps_count / (now - self._fps_timer)
            self._fps_count = 0
            self._fps_timer = now
            self.fps_lbl.setText(f"FPS: {self._current_fps:.1f}")

        # Convert BGR frame to QPixmap
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fh, fw, ch = rgb.shape
        qimg = QImage(rgb.data, fw, fh, ch * fw, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        if self.tracker is not None:
            self.tracker.close()
        self.radial_overlay.close()
        super().closeEvent(event)
