"""Main PySide6 Desktop Studio Window for Vision-Based Hand Gesture Recognition HCI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional
import time

import numpy as np
from PySide6.QtCore import QLibraryInfo, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
import cv2

if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
from PySide6.QtWidgets import (
    QCheckBox,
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
from core.invisibility_cloak import InvisibilityCloak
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
QLabel, QCheckBox {
    background-color: transparent;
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
        self.segmenter_model_path = base_dir / "assets" / "selfie_segmenter.tflite"

        self.setWindowTitle("Touchless HCI Studio — Vision-Based Hand Gesture Recognition")
        self.resize(1240, 780)
        self.setStyleSheet(DARK_STYLESHEET)

        # Core CV + ML + HCI modules
        self.classifier = GestureClassifier(self.csv_path, self.models_dir)
        self.hci = HCIController(execute_os_actions=True)
        self.tracker: Optional[HandTracker] = None
        self.cloak: Optional[InvisibilityCloak] = None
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

        # UI setup
        self._mode_buttons: Dict[str, QPushButton] = {}
        self._build_ui()

        # In-viewport transparent radial overlay (Wayland/X11/Windows safe)
        self.radial_overlay = RadialOverlayWindow(self.video_label)
        self.hci.on_screenshot_requested = self._capture_studio_screenshot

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
        try:
            if self.segmenter_model_path.exists():
                self.cloak = InvisibilityCloak(self.segmenter_model_path, enabled=True)
        except Exception as exc:
            QMessageBox.warning(self, "Invisibility Cloak Init Warning", str(exc))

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

        self.skeleton_toggle = QCheckBox("Skeleton HUD")
        self.skeleton_toggle.setChecked(True)
        self.skeleton_toggle.setToolTip("Show or hide floating neon hand skeleton over the invisible feed")
        h_layout.addWidget(self.skeleton_toggle)

        self.os_toggle = QCheckBox("Live OS Control")
        self.os_toggle.setChecked(True)
        self.os_toggle.toggled.connect(self._on_os_toggle)
        h_layout.addWidget(self.os_toggle)

        self.cloak_btn = QPushButton("Cloak: ON")
        self.cloak_btn.clicked.connect(self._toggle_cloak)
        h_layout.addWidget(self.cloak_btn)
        self._sync_cloak_button()

        self.bg_btn = QPushButton("Lock Room BG (3s)")
        self.bg_btn.setToolTip("Step out of frame for 3s to lock a razor-sharp clean room background")
        self.bg_btn.clicked.connect(self._capture_clean_room_bg)
        h_layout.addWidget(self.bg_btn)

        self.wake_btn = QPushButton("Status: AWAKE")
        self.wake_btn.setStyleSheet(
            "background-color: #065f46; border-color: #34d399; color: #ecfdf5;"
        )
        self.wake_btn.clicked.connect(self._toggle_wake)
        h_layout.addWidget(self.wake_btn)

        self.cam_btn = QPushButton("Stop Camera")
        self.cam_btn.clicked.connect(self._toggle_camera)
        h_layout.addWidget(self.cam_btn)

        root.addWidget(header)

        # Main Tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_workspace_tab(), "Live HCI Workspace")
        self.tabs.addTab(self._build_recorder_tab(), "Custom Gesture Studio")
        self.tabs.addTab(self._build_eval_tab(), "Model Benchmark && Charts")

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
            "MOUSE": "Virtual Mouse  (Left: Point)",
            "MEDIA": "Media && Volume  (Left: Thumbs Up)",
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
        tel_box.setObjectName("TelBox")
        tel_box.setStyleSheet(
            "QFrame#TelBox { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 8px; }"
        )
        t_layout = QVBoxLayout(tel_box)
        t_layout.setContentsMargins(10, 8, 10, 8)
        t_layout.setSpacing(4)
        self.hand_telemetry_lbl = QLabel("Hands Detected: 0")
        self.hand_telemetry_lbl.setWordWrap(True)
        self.dynamic_lbl = QLabel("Dynamic Event: None")
        self.dynamic_lbl.setStyleSheet("color: #34d399;")
        t_layout.addWidget(self.hand_telemetry_lbl)
        t_layout.addWidget(self.dynamic_lbl)
        r_layout.addWidget(tel_box)

        # Quick Bimanual Cheatsheet
        guide = QLabel(
            "<b>Bimanual & Single-Hand Guide:</b><br>"
            "• <b>Peace Sign:</b> Hold <i>Peace</i> briefly to <b>Turn Off Camera</b><br>"
            "• <b>Sleep/Wake Clutch:</b> Hold <i>Fist</i> to Sleep, <i>Open Palm</i> to Wake<br>"
            "• <b>Presentation:</b> Swipe Left/Right or hold <i>Point</i><br>"
            "• <b>Virtual Mouse:</b> Point index to move, <i>Pinch</i> Left-Click, <i>Three</i> Right-Click<br>"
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

        self.retrain_btn = QPushButton("Re-Train && Benchmark All Models (MLP / SVM / RF)")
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

    def _start_camera(self) -> None:
        self.cap = None
        for cam_idx in (0, 1, 2):
            candidate = cv2.VideoCapture(cam_idx)
            if candidate.isOpened():
                ok, test_frame = candidate.read()
                if ok and test_frame is not None:
                    self.cap = candidate
                    break
                candidate.release()

        if self.cap is None or not self.cap.isOpened():
            self.camera_running = False
            self.cam_btn.setText("Retry Camera")
            self.video_label.setText(
                "No active webcam detected (checked indices 0–2).\n"
                "Connect a webcam and click 'Retry Camera'.\n\n"
                "Tip: You can still inspect Model Benchmark & Charts without a webcam."
            )
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if self.cloak is not None:
            self.cloak.reset_background()
        self.camera_running = True
        self.cam_btn.setText("Stop Camera")
        self.timer.start(30)

    def _stop_camera(self, message: str = "Camera Paused") -> None:
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.camera_running = False
        self.cam_btn.setText("Start Camera")
        self.radial_overlay.hide()
        self.video_label.setText(message)

    def _toggle_camera(self) -> None:
        if self.camera_running:
            self._stop_camera("Camera Paused")
        else:
            self._start_camera()

    def _on_os_toggle(self, checked: bool) -> None:
        self.hci.execute_os_actions = checked

    def _toggle_cloak(self) -> None:
        if self.cloak is None:
            return
        self.cloak.enabled = not self.cloak.enabled
        self._sync_cloak_button()

    def _sync_cloak_button(self) -> None:
        active = self.cloak is not None and self.cloak.enabled
        if active:
            self.cloak_btn.setText("Cloak: ON")
            self.cloak_btn.setStyleSheet(
                "background-color: #4c1d95; border-color: #a78bfa; color: #f5f3ff;"
            )
        else:
            self.cloak_btn.setText("Cloak: OFF")
            self.cloak_btn.setStyleSheet("")

    def _capture_clean_room_bg(self) -> None:
        if self.cloak is None or not self.camera_running:
            return
        self.cloak.start_background_countdown(3.0)
        self.action_lbl.setText("Last Action: Step aside — Locking clean room BG in 3s...")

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

    def _capture_studio_screenshot(self) -> None:
        shots_dir = self.base_dir.parent / "Demo" / "screenshots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = shots_dir / f"studio_capture_{ts}.png"
        pix = self.grab()
        pix.save(str(out_path), "PNG")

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
            hands = self.tracker.process_frame(frame, mirrored=True)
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

        # Apply real-time Invisibility Cloak AFTER hand detection (so gestures keep working while invisible!)
        if self.cloak is not None and self.cloak.enabled:
            frame = self.cloak.apply(frame, hands=hands)
        elif self.cloak is not None:
            # Still process active 3s background capture countdown even if cloak was toggled off
            frame = self.cloak.apply(frame, hands=hands)

        if self.tracker is not None and self.skeleton_toggle.isChecked():
            self.tracker.draw_hands(frame, hands)

        snapshot = self.hci.process(hands, frame)

        # Turn off camera when Peace sign triggers camera shutdown (unless actively recording dataset samples)
        if snapshot.stop_camera_requested and not self._recording_label:
            self.action_lbl.setText(f"Last Action: {snapshot.last_action}")
            self.hand_telemetry_lbl.setText("Hands Detected: 0 (Camera Off)")
            self.hold_bar.setValue(0)
            self.hold_bar.setFormat("Camera Turned Off via Peace Sign")
            self._stop_camera("Camera turned off via Peace sign.\nClick 'Start Camera' to resume.")
            return

        # Draw subtle active box & virtual cursor HUD when in MOUSE mode
        if snapshot.mode == "MOUSE":
            fh_cur, fw_cur = frame.shape[:2]
            bx0, by0 = int(0.18 * fw_cur), int(0.18 * fh_cur)
            bx1, by1 = int(0.82 * fw_cur), int(0.82 * fh_cur)
            cv2.rectangle(frame, (bx0, by0), (bx1, by1), (56, 189, 248), 1, cv2.LINE_AA)
            if snapshot.cursor_norm is not None:
                cx_px = int(bx0 + snapshot.cursor_norm[0] * (bx1 - bx0))
                cy_px = int(by0 + snapshot.cursor_norm[1] * (by1 - by0))
                cv2.circle(frame, (cx_px, cy_px), 9, (52, 211, 153), 2, cv2.LINE_AA)
                cv2.circle(frame, (cx_px, cy_px), 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Draw subtle top HUD banner on frame
        cloak_tag = " | CLOAK" if (self.cloak is not None and self.cloak.enabled) else ""
        status_text = f"MODE: {snapshot.mode} | {'AWAKE' if snapshot.awake else 'SLEEPING'}{cloak_tag}"
        cv2.rectangle(frame, (10, 10), (470, 42), (15, 23, 42), -1)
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
        if self.cloak is not None:
            self.cloak.close()
        self.radial_overlay.close()
        super().closeEvent(event)
