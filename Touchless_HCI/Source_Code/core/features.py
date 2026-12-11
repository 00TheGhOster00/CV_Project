"""Feature extraction, normalization, augmentation, and hand geometry helpers."""

from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np

# MediaPipe Hand Landmark indices for readability
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
PINKY_MCP = 17


def landmarks_to_array(landmarks: Sequence) -> np.ndarray:
    """Convert 21 MediaPipe landmarks (objects or tuples) into shape (21, 3) float32 array."""
    pts = []
    for lm in landmarks:
        if hasattr(lm, "x"):
            pts.append((float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))))
        else:
            x = float(lm[0])
            y = float(lm[1])
            z = float(lm[2]) if len(lm) > 2 else 0.0
            pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float32)


def extract_normalized_features(landmarks: Sequence) -> np.ndarray:
    """
    Convert 21 hand landmarks into a 42-D translation- and scale-invariant feature vector.

    Steps:
    1. Take (x, y) coordinates of all 21 landmarks.
    2. Subtract Wrist (index 0) -> Translation Invariance.
    3. Divide by max absolute coordinate -> Scale Invariance (distance-to-camera independent).
    """
    pts = landmarks_to_array(landmarks)[:, :2]  # (21, 2)
    wrist = pts[WRIST].copy()
    relative = pts - wrist
    flat = relative.reshape(-1)
    max_val = float(np.max(np.abs(flat)))
    if max_val > 1e-6:
        flat = flat / max_val
    return flat.astype(np.float32)


def mirror_features(features: np.ndarray) -> np.ndarray:
    """Horizontally mirror a 42-D feature vector (simulates opposite handedness)."""
    mirrored = features.copy()
    mirrored[0::2] *= -1.0
    return mirrored


def augment_feature_vector(
    features: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.015,
    scale_jitter: float = 0.04,
) -> np.ndarray:
    """Apply subtle Gaussian noise and isotropic jitter for robust generalization."""
    scale = 1.0 + rng.normal(0.0, scale_jitter)
    noisy = features * scale + rng.normal(0.0, noise_std, size=features.shape)
    max_val = float(np.max(np.abs(noisy)))
    if max_val > 1e-6:
        noisy = noisy / max_val
    return noisy.astype(np.float32)


def compute_pinch_ratio(landmarks: Sequence) -> float:
    """Return thumb-to-index tip distance normalized by palm size (wrist to middle MCP)."""
    pts = landmarks_to_array(landmarks)[:, :2]
    pinch_dist = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]))
    palm_size = float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]))
    if palm_size < 1e-6:
        return 1.0
    return pinch_dist / palm_size


def get_palm_center(landmarks: Sequence) -> Tuple[float, float]:
    """Return normalized (x, y) center of the palm."""
    pts = landmarks_to_array(landmarks)[:, :2]
    palm_indices = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    center = pts[palm_indices].mean(axis=0)
    return float(center[0]), float(center[1])


def get_index_tip(landmarks: Sequence) -> Tuple[float, float]:
    """Return normalized (x, y) coordinates of the index fingertip."""
    pts = landmarks_to_array(landmarks)[:, :2]
    return float(pts[INDEX_TIP, 0]), float(pts[INDEX_TIP, 1])
