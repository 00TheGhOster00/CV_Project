"""Biomechanically grounded baseline dataset generator for instant out-of-the-box training."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import csv
import math
import numpy as np

from core.features import extract_normalized_features, mirror_features


GESTURE_CLASSES = [
    "open_palm",
    "fist",
    "point",
    "peace",
    "pinch",
    "thumbs_up",
    "three",
    "rock",
]


def _make_hand_pose(
    thumb_ext: bool,
    index_ext: bool,
    middle_ext: bool,
    ring_ext: bool,
    pinky_ext: bool,
    pinch: bool = False,
    thumbs_up_mode: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a realistic 21x2 hand landmark configuration for a given finger state."""
    if rng is None:
        rng = np.random.default_rng(0)

    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [0.0, 0.0]  # Wrist

    # MCP base positions
    mcps = {
        "index": np.array([-0.14, -0.45], dtype=np.float32),
        "middle": np.array([-0.01, -0.48], dtype=np.float32),
        "ring": np.array([0.11, -0.45], dtype=np.float32),
        "pinky": np.array([0.22, -0.40], dtype=np.float32),
    }

    def fill_finger(start_idx: int, mcp: np.ndarray, extended: bool, spread_x: float, length: float) -> None:
        pts[start_idx] = mcp
        if extended:
            pts[start_idx + 1] = mcp + np.array([spread_x * 0.35, -length * 0.42])
            pts[start_idx + 2] = mcp + np.array([spread_x * 0.70, -length * 0.75])
            pts[start_idx + 3] = mcp + np.array([spread_x, -length])
        else:
            # Curled back toward palm
            pts[start_idx + 1] = mcp + np.array([0.0, -length * 0.18])
            pts[start_idx + 2] = mcp + np.array([0.0, 0.02])
            pts[start_idx + 3] = mcp + np.array([0.0, 0.14])

    fill_finger(5, mcps["index"], index_ext, -0.04, 0.48)
    fill_finger(9, mcps["middle"], middle_ext, 0.00, 0.53)
    fill_finger(13, mcps["ring"], ring_ext, 0.03, 0.49)
    fill_finger(17, mcps["pinky"], pinky_ext, 0.07, 0.40)

    # Thumb (landmarks 1..4)
    pts[1] = [-0.14, -0.13]
    pts[2] = [-0.25, -0.27]
    if thumb_ext:
        pts[3] = [-0.35, -0.39]
        pts[4] = [-0.45, -0.50]
    else:
        pts[3] = [-0.17, -0.35]
        pts[4] = [-0.06, -0.38]

    if pinch:
        # Thumb tip and index tip touch above palm
        meet = np.array([-0.20, -0.62], dtype=np.float32) + rng.normal(0.0, 0.012, size=2)
        pts[3] = [-0.26, -0.45]
        pts[4] = meet
        pts[6] = [-0.18, -0.64]
        pts[7] = [-0.20, -0.66]
        pts[8] = meet + np.array([0.01, 0.01], dtype=np.float32)

    if thumbs_up_mode:
        # Sideways fist with thumb straight up
        theta = math.radians(78 + rng.normal(0, 6))
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts = pts @ rot.T
        pts[1] = [-0.06, -0.15]
        pts[2] = [-0.05, -0.32]
        pts[3] = [-0.04, -0.48]
        pts[4] = [-0.03, -0.64]

    # Natural camera perspective + hand tilt + per-joint jitter
    angle = math.radians(float(rng.uniform(-16.0, 16.0)))
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = pts @ rot.T
    pts += rng.normal(0.0, 0.016, size=pts.shape).astype(np.float32)

    return extract_normalized_features(pts)


def ensure_baseline_dataset(csv_path: str | Path, samples_per_class: int = 120) -> Path:
    """Create a baseline gestures.csv if missing so the system trains & runs immediately."""
    csv_path = Path(csv_path)
    if csv_path.exists() and csv_path.stat().st_size > 200:
        return csv_path

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    pose_specs: Dict[str, dict] = {
        "open_palm": dict(thumb_ext=True, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True),
        "fist": dict(thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False),
        "point": dict(thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=False),
        "peace": dict(thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=False, pinky_ext=False),
        "pinch": dict(thumb_ext=True, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True, pinch=True),
        "thumbs_up": dict(thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False, thumbs_up_mode=True),
        "three": dict(thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False),
        "rock": dict(thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=True),
    }

    rows: List[List] = []
    for label, spec in pose_specs.items():
        for i in range(samples_per_class):
            feat = _make_hand_pose(**spec, rng=rng)
            if i % 2 == 1:
                feat = mirror_features(feat)
            rows.append([label] + [round(float(v), 6) for v in feat])

    header = ["label"] + [f"f{i}" for i in range(42)]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    return csv_path
