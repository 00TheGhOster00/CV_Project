"""Warm Obsidian & Terracotta Desktop Studio UI for Touchless HCI."""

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
from core.gesture_icons import DEFAULT_GESTURE_INFO, ensure_gesture_icons
from core.hand_tracker import DetectedHand, HandTracker
from core.hci_controller import HCIController, MODES
from ui.radial_overlay import RadialOverlayWindow


STUDIO_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #141413;
    color: #f5f4f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QFrame#TopBar {
    background-color: #1c1c1a;
    border-bottom: 1px solid #2f2f2a;
}
QFrame#Panel {
    background-color: #1c1c1a;
    border: 1px solid #2f2f2a;
    border-radius: 8px;
}
QFrame#Inset {
    background-color: #232320;
    border: 1px solid #2f2f2a;
    border-radius: 7px;
}
QPushButton {
    background-color: #232320;
    color: #e7e5de;
    border: 1px solid #383832;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2d2d29;
    border-color: #57574e;
}
QPushButton#ActiveMode {
    background-color: #2f201a;
    border: 1px solid #e06c42;
    color: #f9d8cb;
}
QPushButton#PrimaryBtn {
    background-color: #e06c42;
    border: 1px solid #eb7f57;
    color: #141210;
    padding: 10px 16px;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background-color: #ec7f57;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #6b4335;
    border-color: #6b4335;
    color: #a8a69e;
}
QPushButton#GestureCard {
    background-color: #232320;
    border: 1px solid #32322d;
    border-radius: 8px;
    padding: 7px;
    text-align: center;
}
QPushButton#GestureCard:hover {
    border-color: #6b685f;
    background-color: #2a2a26;
}
QPushButton#GestureCardSelected {
    background-color: #2c201b;
    border: 2px solid #e06c42;
    border-radius: 8px;
    padding: 6px;
    text-align: center;
}
QLineEdit {
    background-color: #141413;
    border: 1px solid #383832;
    border-radius: 6px;
    padding: 8px 10px;
    color: #f5f4f0;
}
QLineEdit:focus {
    border-color: #e06c42;
}
QTabWidget::pane {
    border: none;
    background-color: #141413;
}
QTabBar {
    background-color: #1c1c1a;
    border-bottom: 1px solid #2f2f2a;
}
QTabBar::tab {
    background-color: transparent;
    color: #8f8d84;
    padding: 10px 20px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}
QTabBar::tab:hover {
    color: #d6d3cb;
}
QTabBar::tab:selected {
    color: #f5f4f0;
    border-bottom: 2px solid #e06c42;
}
QTableWidget {
    background-color: #1c1c1a;
    border: 1px solid #2f2f2a;
    gridline-color: #292925;
    border-radius: 6px;
    color: #f5f4f0;
}
QHeaderView::section {
    background-color: #232320;
    color: #d6d3cb;
    padding: 7px;
    border: none;
    border-bottom: 1px solid #2f2f2a;
    font-weight: 600;
}
QProgressBar {
    background-color: #232320;
    border: 1px solid #32322d;
    border-radius: 5px;
    text-align: center;
    height: 18px;
    color: #f5f4f0;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #e06c42;
    border-radius: 4px;
}
QCheckBox {
    spacing: 8px;
    color: #d6d3cb;
    background: transparent;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #57574e;
    background-color: #232320;
}
QCheckBox::indicator:checked {
    background-color: #e06c42;
    border-color: #e06c42;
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


class GestureCardButton(QPushButton):
    """Clickable default gesture card displaying pose thumbnail, title, and sample count."""

    def __init__(self, gesture_id: str, title: str, icon_path: Path) -> None:
        super().__init__()
        self.gesture_id = gesture_id
        self.setObjectName("GestureCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumSize(135, 165)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setStyleSheet("background: transparent; border: none;")
        if icon_path.exists():
            pix = QPixmap(str(icon_path)).scaled(
                98, 98, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.img_lbl.setPixmap(pix)
        layout.addWidget(self.img_lbl)

        self.title_lbl = QLabel(title)
        self.title_lbl.setAlignment(Qt.AlignCenter)
        self.title_lbl.setStyleSheet(
            "font-weight: 700; font-size: 12px; color: #f5f4f0; background: transparent;"
        )
        layout.addWidget(self.title_lbl)

        self.count_lbl = QLabel("0 samples")
        self.count_lbl.setAlignment(Qt.AlignCenter)
        self.count_lbl.setStyleSheet(
            "font-size: 11px; color: #a8a69e; background: transparent;"
        )
        layout.addWidget(self.count_lbl)

    def set_selected(self, selected: bool) -> None:
        self.setObjectName("GestureCardSelected" if selected else "GestureCard")
        self.style().unpolish(self)
        self.style().polish(self)

    def set_sample_count(self, count: int) -> None:
        self.count_lbl.setText(f"{count} samples")


class MainWindow(QMainWindow):
    """Main Desktop Application for Touchless HCI."""

    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self.base_dir = base_dir
        self.csv_path = base_dir / "data" / "gestures.csv"
        self.models_dir = base_dir / "models"
        self.model_task_path = base_dir / "assets" / "hand_landmarker.task"
        self.icons_dir = base_dir / "assets" / "gestures"
        self.gesture_icons = ensure_gesture_icons(self.icons_dir)

        self.setWindowTitle("Touchless HCI — Hand Gesture Studio")
        self.resize(1260, 800)
        self.setStyleSheet(STUDIO_STYLESHEET)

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

        # Training state
        self._selected_train_gesture: str = "open_palm"
        self._recording_label: str = ""
        self._recording_target: int = 60
        self._recorded_vectors: List[np.ndarray] = []
        self._retrain_worker: Optional[RetrainWorker] = None

        # Translucent floating radial overlay
        self.radial_overlay = RadialOverlayWindow()

        self._mode_buttons: Dict[str, QPushButton] = {}
        self._gesture_cards: Dict[str, GestureCardButton] = {}
        self._build_ui()
        self._select_training_gesture("open_palm")
        self._refresh_evaluation_views()

        # Frame loop timer (~30 FPS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._process_tick)
        self._start_camera()

    def _init_tracker(self) -> None:
        try:
            self.tracker = HandTracker(self.model_task_path, max_num_hands=2, flip_handedness=True)
        except Exception as exc:
            QMessageBox.critical(self, "MediaPipe Init Error", str(exc))

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sleek Integrated Top Toolbar
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        h_layout = QHBoxLayout(topbar)
        h_layout.setContentsMargins(18, 10, 18, 10)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title_lbl = QLabel("Touchless HCI Studio")
        title_lbl.setStyleSheet("font-size: 16px; font-weight: 700; color: #f5f4f0; background: transparent;")
        sub_lbl = QLabel(
            f"MediaPipe 21-Landmark Pipeline  •  Classifier: {self.classifier.model_name}"
        )
        sub_lbl.setStyleSheet("font-size: 12px; color: #a8a69e; background: transparent;")
        self.header_sub_lbl = sub_lbl
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)
        h_layout.addLayout(title_box)
        h_layout.addStretch()

        self.os_toggle = QCheckBox("Live OS Control")
        self.os_toggle.setChecked(True)
        self.os_toggle.toggled.connect(self._on_os_toggle)
        h_layout.addWidget(self.os_toggle)

        self.wake_btn = QPushButton("Status: AWAKE")
        self.wake_btn.clicked.connect(self._toggle_wake)
        h_layout.addWidget(self.wake_btn)

        self.cam_btn = QPushButton("Stop Camera")
        self.cam_btn.clicked.connect(self._toggle_camera)
        h_layout.addWidget(self.cam_btn)

        root.addWidget(topbar)

        # Underline Tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_workspace_tab(), "Live Workspace")
        self.tabs.addTab(self._build_recorder_tab(), "Train & Calibrate")
        self.tabs.addTab(self._build_eval_tab(), "Model Benchmark")

    def _build_workspace_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # Left: Viewport + Status
        video_panel = QFrame()
        video_panel.setObjectName("Panel")
        v_layout = QVBoxLayout(video_panel)
        v_layout.setContentsMargins(12, 12, 12, 12)
        v_layout.setSpacing(8)

        self.video_label = QLabel("Starting webcam...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(680, 460)
        self.video_label.setStyleSheet(
            "background-color: #0d0d0c; border: 1px solid #2f2f2a; border-radius: 6px; color: #75736b; font-size: 14px;"
        )
        v_layout.addWidget(self.video_label, 1)

        hud_row = QHBoxLayout()
        self.action_lbl = QLabel("Last Action: System Ready")
        self.action_lbl.setStyleSheet("font-weight: 600; color: #e06c42; background: transparent;")
        self.fps_lbl = QLabel("FPS: --")
        self.fps_lbl.setStyleSheet("color: #a8a69e; font-family: Consolas; background: transparent;")
        hud_row.addWidget(self.action_lbl, 1)
        hud_row.addWidget(self.fps_lbl)
        v_layout.addLayout(hud_row)

        self.hold_bar = QProgressBar()
        self.hold_bar.setRange(0, 100)
        self.hold_bar.setValue(0)
        self.hold_bar.setFormat("Hold-to-Confirm: Idle")
        v_layout.addWidget(self.hold_bar)

        layout.addWidget(video_panel, 3)

        # Right: Mode Inspector
        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_panel.setMinimumWidth(330)
        right_panel.setMaximumWidth(375)
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(14, 14, 14, 14)
        r_layout.setSpacing(8)

        mode_title = QLabel("Active Mode (Click or Left Hand)")
        mode_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #f5f4f0; background: transparent;")
        r_layout.addWidget(mode_title)

        mode_descriptions = {
            "PRESENTATION": "Presentation  (Left: Three)",
            "MOUSE": "Virtual Mouse  (Left: Peace)",
            "MEDIA": "Media & Volume  (Left: Thumbs Up)",
            "AIR_CANVAS": "Air Canvas Draw  (Left: Rock)",
            "RADIAL_MENU": "Radial Menu  (Left: Open Palm)",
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

        tel_box = QFrame()
        tel_box.setObjectName("Inset")
        t_layout = QVBoxLayout(tel_box)
        t_layout.setContentsMargins(10, 8, 10, 8)
        self.hand_telemetry_lbl = QLabel("Hands Detected: 0")
        self.hand_telemetry_lbl.setStyleSheet("background: transparent; color: #f5f4f0;")
        self.dynamic_lbl = QLabel("Dynamic Event: None")
        self.dynamic_lbl.setStyleSheet("background: transparent; color: #84a972; font-weight: 600;")
        t_layout.addWidget(self.hand_telemetry_lbl)
        t_layout.addWidget(self.dynamic_lbl)
        r_layout.addWidget(tel_box)

        guide = QLabel(
            "<b>Control Guide:</b><br>"
            "• <b>Sleep/Wake:</b> Hold <i>Fist</i> to Sleep, <i>Open Palm</i> to Wake<br>"
            "• <b>Presentation:</b> Swipe Left/Right or hold <i>Point / Peace</i><br>"
            "• <b>Virtual Mouse:</b> Move with <i>Index</i>, <i>Pinch</i> to Click<br>"
            "• <b>Air Canvas:</b> <i>Point</i> draws, <i>Pinch</i> changes color, hold <i>Palm</i> clears<br>"
            "• <b>Two-Hand Zoom:</b> Move both palms apart / together"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("font-size: 12px; color: #a8a69e; background: transparent; line-height: 1.45;")
        r_layout.addWidget(guide)
        r_layout.addStretch()

        layout.addWidget(right_panel, 1)
        return tab

    def _build_recorder_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # Left Panel: Clickable Default Gesture Cards + Custom Gesture Input
        left_panel = QFrame()
        left_panel.setObjectName("Panel")
        l_layout = QVBoxLayout(left_panel)
        l_layout.setContentsMargins(14, 14, 14, 14)
        l_layout.setSpacing(10)

        lbl = QLabel("1. Select a Gesture to Calibrate")
        lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f4f0; background: transparent;")
        l_layout.addWidget(lbl)

        cards_grid = QGridLayout()
        cards_grid.setSpacing(8)
        for idx, (gid, info) in enumerate(DEFAULT_GESTURE_INFO.items()):
            card = GestureCardButton(gid, info["title"], self.gesture_icons[gid])
            card.clicked.connect(lambda checked=False, g=gid: self._select_training_gesture(g))
            self._gesture_cards[gid] = card
            cards_grid.addWidget(card, idx // 4, idx % 4)
        l_layout.addLayout(cards_grid)

        custom_box = QFrame()
        custom_box.setObjectName("Inset")
        c_layout = QHBoxLayout(custom_box)
        c_layout.setContentsMargins(10, 8, 10, 8)
        c_lbl = QLabel("Custom Gesture:")
        c_lbl.setStyleSheet("font-weight: 600; background: transparent; color: #d6d3cb;")
        self.gesture_name_input = QLineEdit()
        self.gesture_name_input.setPlaceholderText("e.g., call_me, ok_sign...")
        use_custom_btn = QPushButton("Select Custom")
        use_custom_btn.clicked.connect(self._select_custom_gesture_from_input)
        c_layout.addWidget(c_lbl)
        c_layout.addWidget(self.gesture_name_input, 1)
        c_layout.addWidget(use_custom_btn)
        l_layout.addWidget(custom_box)
        l_layout.addStretch()

        # Right Panel: Live Mini Camera + Reference Pose + Record & Retrain
        right_panel = QFrame()
        right_panel.setObjectName("Panel")
        right_panel.setMinimumWidth(430)
        right_panel.setMaximumWidth(500)
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(14, 14, 14, 14)
        r_layout.setSpacing(10)

        cam_hdr = QLabel("2. Mini Camera Preview")
        cam_hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f4f0; background: transparent;")
        r_layout.addWidget(cam_hdr)

        self.mini_video_label = QLabel("Webcam Preview")
        self.mini_video_label.setAlignment(Qt.AlignCenter)
        self.mini_video_label.setMinimumSize(390, 225)
        self.mini_video_label.setMaximumHeight(245)
        self.mini_video_label.setStyleSheet(
            "background-color: #0d0d0c; border: 1px solid #2f2f2a; border-radius: 6px; color: #75736b; font-size: 13px;"
        )
        r_layout.addWidget(self.mini_video_label)

        ref_card = QFrame()
        ref_card.setObjectName("Inset")
        ref_layout = QHBoxLayout(ref_card)
        ref_layout.setContentsMargins(10, 8, 10, 8)

        self.ref_img_lbl = QLabel()
        self.ref_img_lbl.setFixedSize(96, 96)
        self.ref_img_lbl.setAlignment(Qt.AlignCenter)
        self.ref_img_lbl.setStyleSheet("background: transparent;")
        ref_layout.addWidget(self.ref_img_lbl)

        ref_text_col = QVBoxLayout()
        self.ref_title_lbl = QLabel("Selected: Open Palm")
        self.ref_title_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f4f0; background: transparent;")
        self.ref_cue_lbl = QLabel("Imitate this pose: All 5 fingers open")
        self.ref_cue_lbl.setWordWrap(True)
        self.ref_cue_lbl.setStyleSheet("font-size: 12px; color: #a8a69e; background: transparent;")
        self.ref_count_lbl = QLabel("Samples in dataset: 0")
        self.ref_count_lbl.setStyleSheet("font-size: 12px; color: #e06c42; font-weight: 600; background: transparent;")
        ref_text_col.addWidget(self.ref_title_lbl)
        ref_text_col.addWidget(self.ref_cue_lbl)
        ref_text_col.addWidget(self.ref_count_lbl)
        ref_layout.addLayout(ref_text_col, 1)
        r_layout.addWidget(ref_card)

        self.record_btn = QPushButton("Record 60 Frames for 'open_palm'")
        self.record_btn.setObjectName("PrimaryBtn")
        self.record_btn.clicked.connect(self._start_recording)
        r_layout.addWidget(self.record_btn)

        self.record_progress = QProgressBar()
        self.record_progress.setRange(0, 60)
        self.record_progress.setValue(0)
        self.record_progress.setFormat("Ready — Match pose in Mini Camera")
        r_layout.addWidget(self.record_progress)

        self.retrain_btn = QPushButton("Re-Train & Benchmark Models")
        self.retrain_btn.clicked.connect(self._trigger_retrain)
        r_layout.addWidget(self.retrain_btn)

        self.retrain_status_lbl = QLabel("")
        self.retrain_status_lbl.setStyleSheet("color: #84a972; font-weight: 600; background: transparent;")
        self.retrain_status_lbl.setWordWrap(True)
        r_layout.addWidget(self.retrain_status_lbl)
        r_layout.addStretch()

        layout.addWidget(left_panel, 3)
        layout.addWidget(right_panel, 2)
        return tab

    def _build_eval_tab(self) -> QWidget:
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        top_card = QFrame()
        top_card.setObjectName("Panel")
        tc_layout = QVBoxLayout(top_card)
        tc_layout.setContentsMargins(14, 12, 14, 12)

        self.eval_summary_lbl = QLabel("Model Benchmark Summary")
        self.eval_summary_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f4f0; background: transparent;")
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

    def _select_training_gesture(self, gesture_id: str) -> None:
        self._selected_train_gesture = gesture_id
        for gid, card in self._gesture_cards.items():
            card.set_selected(gid == gesture_id)

        info = DEFAULT_GESTURE_INFO.get(gesture_id)
        if info:
            self.ref_title_lbl.setText(f"Selected: {info['title']}")
            self.ref_cue_lbl.setText(f"Imitate this pose: {info['cue']}")
            icon_path = self.gesture_icons.get(gesture_id)
            if icon_path and icon_path.exists():
                self.ref_img_lbl.setPixmap(
                    QPixmap(str(icon_path)).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
        else:
            self.ref_title_lbl.setText(f"Custom Gesture: {gesture_id}")
            self.ref_cue_lbl.setText("Hold your custom hand pose steadily inside the Mini Camera.")
            self.ref_img_lbl.clear()
            self.ref_img_lbl.setText("Custom")

        self.record_btn.setText(f"Record 60 Frames for '{gesture_id}'")
        self._update_selected_count_label()

    def _select_custom_gesture_from_input(self) -> None:
        name = self.gesture_name_input.text().strip().lower().replace(" ", "_")
        if not name:
            QMessageBox.warning(self, "Empty Name", "Enter a custom gesture name first.")
            return
        self._select_training_gesture(name)

    def _update_selected_count_label(self) -> None:
        try:
            counts = get_dataset_summary(self.csv_path)
        except Exception:
            counts = {}
        cnt = counts.get(self._selected_train_gesture, 0)
        self.ref_count_lbl.setText(f"Samples in dataset: {cnt}")

    def _start_camera(self) -> None:
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.camera_running = False
            self.cam_btn.setText("Retry Camera")
            msg = "No webcam detected on index 0.\nConnect a webcam and click 'Retry Camera'."
            self.video_label.setText(msg)
            self.mini_video_label.setText("No webcam detected")
            return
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
            self.mini_video_label.setText("Camera Paused")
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
                "background-color: #202a1d; border: 1px solid #84a972; color: #c7e0b8;"
            )
        else:
            self.wake_btn.setText("Status: SLEEPING")
            self.wake_btn.setStyleSheet(
                "background-color: #2c2416; border: 1px solid #e0a442; color: #f5d89e;"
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
        label = self._selected_train_gesture.strip().lower().replace(" ", "_")
        if not label:
            QMessageBox.warning(self, "Missing Gesture", "Select a gesture card or enter a custom name.")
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
            f"MediaPipe 21-Landmark Pipeline  •  Classifier: {self.classifier.model_name}"
        )
        self._refresh_evaluation_views()

    def _on_retrain_failed(self, err: str) -> None:
        self.retrain_btn.setEnabled(True)
        self.retrain_status_lbl.setText(f"Retrain failed: {err}")

    def _refresh_evaluation_views(self) -> None:
        try:
            counts = get_dataset_summary(self.csv_path)
        except Exception:
            counts = {}

        for gid, card in self._gesture_cards.items():
            card.set_sample_count(counts.get(gid, 0))
        self._update_selected_count_label()

        summary = self.classifier.summary or {}
        models = summary.get("models", {})
        best = summary.get("best_model", "")
        self.eval_summary_lbl.setText(
            f"Model Benchmark Summary — Best: {best}  |  Raw Samples: {summary.get('num_samples_raw', 0)}  "
            f"|  Augmented Train: {summary.get('num_train_augmented', 0)}"
        )

        self.eval_table.setRowCount(len(models))
        for row_idx, (name, metrics) in enumerate(models.items()):
            tag = f"{name} (Best)" if name == best else name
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

        frame = cv2.flip(frame, 1)

        hands: List[DetectedHand] = []
        if self.tracker is not None:
            hands = self.tracker.process_frame(frame)
            for h in hands:
                pred = self.classifier.predict(h.features)
                h.predicted_gesture = pred.label
                h.gesture_confidence = pred.confidence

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
                        f"Saved {added} samples for '{finished_lbl}' — Click Re-Train!"
                    )
                    self._refresh_evaluation_views()

            self.tracker.draw_hands(frame, hands)

        prev_os = self.hci.execute_os_actions
        if self.tabs.currentIndex() != 0:
            self.hci.execute_os_actions = False
        snapshot = self.hci.process(hands, frame)
        self.hci.execute_os_actions = prev_os

        status_text = f"MODE: {snapshot.mode} | {'AWAKE' if snapshot.awake else 'SLEEPING'}"
        cv2.rectangle(frame, (10, 10), (410, 40), (24, 24, 22), -1)
        cv2.putText(
            frame,
            status_text,
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (245, 244, 240) if snapshot.awake else (224, 164, 66),
            1,
            cv2.LINE_AA,
        )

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
            visible=snapshot.radial_open and snapshot.awake and self.tabs.currentIndex() == 0,
            selected_idx=snapshot.radial_selected_idx,
            progress=snapshot.radial_hover_progress,
        )

        self._fps_count += 1
        now = time.monotonic()
        if now - self._fps_timer >= 0.5:
            self._current_fps = self._fps_count / (now - self._fps_timer)
            self._fps_count = 0
            self._fps_timer = now
            self.fps_lbl.setText(f"FPS: {self._current_fps:.1f}")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fh, fw, ch = rgb.shape
        qimg = QImage(rgb.data, fw, fh, ch * fw, QImage.Format_RGB888)
        base_pix = QPixmap.fromImage(qimg)

        if self.tabs.currentIndex() == 1:
            self.mini_video_label.setPixmap(
                base_pix.scaled(
                    self.mini_video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
        else:
            self.video_label.setPixmap(
                base_pix.scaled(
                    self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        if self.tracker is not None:
            self.tracker.close()
        self.radial_overlay.close()
        super().closeEvent(event)
