"""Automated unit and integration tests for Touchless HCI CV/ML pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent.parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from core.dataset_bootstrap import GESTURE_CLASSES, ensure_baseline_dataset
from core.dynamic_gestures import DynamicGestureTracker
from core.features import compute_pinch_ratio, extract_normalized_features, mirror_features
from core.gesture_classifier import GestureClassifier
from core.hand_tracker import DetectedHand, HandTracker
from core.hci_controller import HCIController
from core.invisibility_cloak import InvisibilityCloak


class TestTouchlessPipeline(unittest.TestCase):
    def test_translation_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
        shifted_scaled = base * 2.5 + np.array([1.2, -0.4, 0.0], dtype=np.float32)

        f1 = extract_normalized_features(base)
        f2 = extract_normalized_features(shifted_scaled)

        self.assertEqual(f1.shape, (42,))
        np.testing.assert_allclose(f1, f2, atol=1e-5)

    def test_mirror_invariance_is_involution(self) -> None:
        vec = np.linspace(-1.0, 1.0, 42, dtype=np.float32)
        restored = mirror_features(mirror_features(vec))
        np.testing.assert_allclose(vec, restored, atol=1e-6)

    def test_training_benchmark_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = ensure_baseline_dataset(tmp_path / "gestures.csv", samples_per_class=60)
            clf = GestureClassifier(csv_path, tmp_path / "models")

            self.assertIn(clf.model_name, {"MLP Neural Net", "SVM (RBF Kernel)", "Random Forest"})
            self.assertEqual(set(clf.classes), set(GESTURE_CLASSES))
            self.assertTrue((tmp_path / "models" / "model_comparison.png").exists())
            self.assertTrue((tmp_path / "models" / "confusion_matrix.png").exists())

            best_acc = clf.summary["models"][clf.model_name]["accuracy"]
            self.assertGreater(best_acc, 0.90)

    def test_dynamic_swipe_and_zoom(self) -> None:
        tracker = DynamicGestureTracker()
        # Simulate fast swipe right
        swipe_events = []
        for i in range(8):
            ev = tracker.update_single_hand("Right", (0.25 + i * 0.04, 0.50), 1.0 + i * 0.04)
            if ev is not None:
                swipe_events.append(ev)
        self.assertTrue(any(e.name == "SWIPE_RIGHT" for e in swipe_events))

        tracker.reset()
        # Simulate two-hand zoom in (hands moving apart)
        zoom_events = []
        for i in range(9):
            spread = 0.08 + i * 0.025
            ev = tracker.update_two_hands((0.5 - spread, 0.5), (0.5 + spread, 0.5), 2.0 + i * 0.04)
            if ev is not None:
                zoom_events.append(ev)
        self.assertTrue(any(e.name == "ZOOM_IN" for e in zoom_events))

    def test_hci_bimanual_mode_switch_and_canvas(self) -> None:
        hci = HCIController(execute_os_actions=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_lms = [(0.5, 0.5, 0.0)] * 21
        dummy_feat = np.zeros(42, dtype=np.float32)

        left = DetectedHand("Left", 0.95, dummy_lms, dummy_feat, (0.3, 0.5), (0.3, 0.4), "rock", 0.95)
        right = DetectedHand("Right", 0.95, dummy_lms, dummy_feat, (0.7, 0.5), (0.7, 0.4), "point", 0.95)

        snap = hci.process([left, right], frame, now=10.0)
        self.assertEqual(snap.mode, "AIR_CANVAS")
        self.assertGreater(compute_pinch_ratio(dummy_lms), 0.5)

    def test_hold_to_confirm_isolation_and_stale_expiry(self) -> None:
        hci = HCIController(execute_os_actions=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_lms = [(0.5, 0.5, 0.0)] * 21
        dummy_feat = np.zeros(42, dtype=np.float32)

        # Simultaneous bimanual holds (Left fist clutch + Right point) must not deadlock each other
        left = DetectedHand("Left", 0.95, dummy_lms, dummy_feat, (0.3, 0.5), (0.3, 0.4), "fist", 0.95)
        right = DetectedHand("Right", 0.95, dummy_lms, dummy_feat, (0.7, 0.5), (0.7, 0.4), "point", 0.95)
        hci.process([left, right], frame, now=1.00)
        snap = hci.process([left, right], frame, now=1.10)
        self.assertGreater(snap.hold_progress, 0.15)

        # Stale hold (>0.16s gap) must reset to 0 instead of firing instantaneously
        hci2 = HCIController(execute_os_actions=False)
        single = DetectedHand("Right", 0.95, dummy_lms, dummy_feat, (0.5, 0.5), (0.5, 0.4), "point", 0.95)
        idle = DetectedHand("Right", 0.95, dummy_lms, dummy_feat, (0.5, 0.5), (0.5, 0.4), "open_palm", 0.95)
        hci2.process([single], frame, now=5.00)
        hci2.process([idle], frame, now=6.00)
        snap_fresh = hci2.process([single], frame, now=6.50)
        self.assertEqual(snap_fresh.hold_progress, 0.0)

    def test_peace_sign_toggles_invisibility_cloak(self) -> None:
        hci = HCIController(execute_os_actions=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_lms = [(0.5, 0.5, 0.0)] * 21
        dummy_feat = np.zeros(42, dtype=np.float32)
        peace_hand = DetectedHand("Right", 0.96, dummy_lms, dummy_feat, (0.5, 0.5), (0.5, 0.4), "peace", 0.95)

        snap0 = hci.process([peace_hand], frame, now=10.00)
        self.assertFalse(snap0.toggle_cloak_requested)
        hci.process([peace_hand], frame, now=10.15)
        hci.process([peace_hand], frame, now=10.30)
        snap1 = hci.process([peace_hand], frame, now=10.40)
        self.assertTrue(snap1.toggle_cloak_requested)

    def test_invisibility_cloak_erases_hand_region(self) -> None:
        seg_file = SOURCE_DIR / "assets" / "selfie_segmenter.tflite"
        self.assertTrue(seg_file.exists())
        cloak = InvisibilityCloak(seg_file, enabled=True)

        clean_bg = np.full((240, 320, 3), 40, dtype=np.uint8)
        cloak.capture_background_frame(clean_bg)

        # Place a bright white hand block at center and pass matching 21 landmarks
        frame_with_hand = clean_bg.copy()
        frame_with_hand[90:150, 130:190] = 250
        lms = [(0.50, 0.50, 0.0)] * 21
        hand = DetectedHand("Right", 0.99, lms, np.zeros(42, dtype=np.float32), (0.5, 0.5), (0.5, 0.4))

        cloaked = cloak.apply(frame_with_hand, hands=[hand])
        self.assertEqual(cloaked.shape, frame_with_hand.shape)
        # Center bright patch should be replaced back toward clean_bg (~40)
        self.assertLess(float(cloaked[115:125, 155:165].mean()), 80.0)
        cloak.close()

    def test_mediapipe_landmarker_loads(self) -> None:
        task_file = SOURCE_DIR / "assets" / "hand_landmarker.task"
        self.assertTrue(task_file.exists())
        tracker = HandTracker(task_file, max_num_hands=2)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        hands = tracker.process_frame(blank)
        self.assertEqual(hands, [])
        tracker.close()


if __name__ == "__main__":
    unittest.main()
