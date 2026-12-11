"""MediaPipe HandLandmarker wrapper (Tasks API 0.10+) with neon HUD rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from core.features import extract_normalized_features, get_index_tip, get_palm_center


HAND_CONNECTIONS = [
    (conn.start, conn.end) for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
]


@dataclass
class DetectedHand:
    """Structured output for a single detected hand in a frame."""

    handedness: str  # "Left" or "Right"
    score: float
    landmarks: List[Tuple[float, float, float]]  # 21 normalized (x, y, z)
    features: np.ndarray  # 42-D normalized feature vector
    palm_xy: Tuple[float, float]
    index_xy: Tuple[float, float]
    predicted_gesture: str = ""
    gesture_confidence: float = 0.0


class HandTracker:
    """Real-time dual-hand landmark detector using MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: str | Path,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. Please place hand_landmarker.task there."
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = 0

    def process_frame(self, bgr_frame: np.ndarray, mirrored: bool = False) -> List[DetectedHand]:
        """Detect hands and extract normalized 42-D feature vectors from a BGR OpenCV frame.

        Note: MediaPipe Tasks HandLandmarker assumes un-mirrored input images when predicting
        handedness. When `bgr_frame` has already been horizontally flipped for a selfie view
        (`mirrored=True`), Left/Right labels are inverted back so `handedness` matches the
        user's physical hand while landmark (x, y) coordinates stay aligned with the flipped frame.
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms

        result = self._landmarker.detect_for_video(mp_image, now_ms)
        hands: List[DetectedHand] = []

        if not result.hand_landmarks:
            return hands

        for idx, lm_list in enumerate(result.hand_landmarks):
            handedness = "Right"
            score = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = cat.category_name or "Right"
                if mirrored:
                    if handedness == "Left":
                        handedness = "Right"
                    elif handedness == "Right":
                        handedness = "Left"
                score = float(cat.score)

            coords = [(float(p.x), float(p.y), float(p.z)) for p in lm_list]
            features = extract_normalized_features(coords)
            palm_xy = get_palm_center(coords)
            index_xy = get_index_tip(coords)

            hands.append(
                DetectedHand(
                    handedness=handedness,
                    score=score,
                    landmarks=coords,
                    features=features,
                    palm_xy=palm_xy,
                    index_xy=index_xy,
                )
            )

        return hands

    def draw_hands(self, frame: np.ndarray, hands: List[DetectedHand]) -> np.ndarray:
        """Render sleek neon skeleton, fingertip highlights, and gesture labels onto the frame."""
        h, w = frame.shape[:2]
        for hand in hands:
            # Left = warm cyan/teal, Right = vibrant violet/emerald accent
            line_color = (245, 190, 60) if hand.handedness == "Left" else (120, 240, 140)
            joint_color = (255, 255, 255)

            pts_px = [(int(x * w), int(y * h)) for (x, y, _) in hand.landmarks]

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts_px[start_idx], pts_px[end_idx], line_color, 2, cv2.LINE_AA)

            for i, (px, py) in enumerate(pts_px):
                radius = 5 if i in (4, 8, 12, 16, 20) else 3
                fill = (0, 215, 255) if i in (4, 8) else joint_color
                cv2.circle(frame, (px, py), radius, fill, -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), radius + 1, line_color, 1, cv2.LINE_AA)

            # Draw badge near wrist
            wx, wy = pts_px[0]
            label = f"{hand.handedness[0]}: {hand.predicted_gesture or '...'}"
            if hand.gesture_confidence > 0:
                label += f" ({int(hand.gesture_confidence * 100)}%)"

            tx = max(10, min(w - 220, wx - 40))
            ty = max(28, min(h - 15, wy + 28))
            cv2.rectangle(frame, (tx - 6, ty - 20), (tx + len(label) * 9 + 8, ty + 6), (18, 22, 32), -1)
            cv2.rectangle(frame, (tx - 6, ty - 20), (tx + len(label) * 9 + 8, ty + 6), line_color, 1)
            cv2.putText(
                frame,
                label,
                (tx, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 245, 255),
                1,
                cv2.LINE_AA,
            )

        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
