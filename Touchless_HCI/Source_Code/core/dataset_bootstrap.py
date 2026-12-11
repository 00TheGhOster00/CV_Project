"""3D biomechanically articulated hand landmark dataset generator for realistic out-of-the-box training."""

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


def _rot3d(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Construct a 3D rotation matrix Rz(roll) @ Ry(yaw) @ Rx(pitch)."""
    px, py, pz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    cx, sx = math.cos(px), math.sin(px)
    cy, sy = math.cos(py), math.sin(py)
    cz, sz = math.cos(pz), math.sin(pz)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ ry @ rx


def _articulate_finger_3d(
    mcp: np.ndarray,
    lengths: tuple[float, float, float],
    splay_rad: float,
    curl: float,
    inward_bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (PIP, DIP, TIP) in 3D given MCP base, bone lengths, splay angle, and curl in [0, 1]."""
    c = float(np.clip(curl, 0.0, 1.05))
    # Joint flexion angles (radians) forward toward camera/palm (-z) and downward (+y)
    theta1 = c * math.radians(82.0)
    theta2 = theta1 + c * math.radians(96.0)
    theta3 = theta2 + c * math.radians(68.0)

    # Finger plane axis: upward (-y) tilted laterally by splay_rad; curls inward toward palm center
    ux = math.sin(splay_rad) * (1.0 - 0.55 * c) + inward_bias * c
    uy = -math.cos(splay_rad)

    def seg_vec(length: float, theta: float) -> np.ndarray:
        planar = length * math.cos(theta)
        depth = -length * math.sin(theta)
        return np.array([ux * planar, uy * planar, depth], dtype=np.float32)

    pip = mcp + seg_vec(lengths[0], theta1)
    dip = pip + seg_vec(lengths[1], theta2)
    tip = dip + seg_vec(lengths[2], theta3)
    return pip, dip, tip


def _make_hand_pose(
    pose_name: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a realistic 3D-projected 21-landmark hand pose with multi-subject variation."""
    if rng is None:
        rng = np.random.default_rng(0)

    pts3 = np.zeros((21, 3), dtype=np.float32)
    pts3[0] = [0.0, 0.0, 0.0]  # Wrist

    # Virtual subject anatomical proportions
    palm_w = float(rng.normal(1.0, 0.07))
    palm_h = float(rng.normal(1.0, 0.06))
    finger_scale = float(rng.normal(1.0, 0.06))

    mcps = {
        "index": np.array([-0.145 * palm_w, -0.44 * palm_h, 0.0], dtype=np.float32),
        "middle": np.array([-0.020 * palm_w, -0.47 * palm_h, -0.005], dtype=np.float32),
        "ring": np.array([0.095 * palm_w, -0.44 * palm_h, 0.008], dtype=np.float32),
        "pinky": np.array([0.195 * palm_w, -0.385 * palm_h, 0.020], dtype=np.float32),
    }

    bone_Specs = {
        "index": (0.21 * finger_scale, 0.14 * finger_scale, 0.11 * finger_scale),
        "middle": (0.235 * finger_scale, 0.155 * finger_scale, 0.12 * finger_scale),
        "ring": (0.215 * finger_scale, 0.145 * finger_scale, 0.115 * finger_scale),
        "pinky": (0.17 * finger_scale, 0.115 * finger_scale, 0.095 * finger_scale),
    }

    # Natural casual/transition posture variation (~16% of frames mimic relaxed webcam transitions)
    casual = float(rng.uniform(0.18, 0.34)) if rng.random() < 0.16 else 0.0

    def ext_curl() -> float:
        return float(np.clip(rng.normal(0.08 + casual, 0.085), 0.0, 0.52))

    def fold_curl() -> float:
        return float(np.clip(rng.normal(0.86 - casual, 0.095), 0.42, 1.05))

    splay_scale = float(rng.uniform(0.75, 1.35))
    splays = {
        "index": math.radians(-10.0 * splay_scale + rng.normal(0.0, 2.2)),
        "middle": math.radians(-1.0 * splay_scale + rng.normal(0.0, 1.8)),
        "ring": math.radians(7.5 * splay_scale + rng.normal(0.0, 2.0)),
        "pinky": math.radians(16.5 * splay_scale + rng.normal(0.0, 2.8)),
    }

    # Default finger curls per gesture
    if pose_name == "open_palm":
        curls = {k: ext_curl() for k in mcps}
        thumb_ext = True
    elif pose_name == "fist":
        curls = {k: fold_curl() for k in mcps}
        thumb_ext = False
    elif pose_name == "point":
        curls = {
            "index": ext_curl(),
            "middle": fold_curl(),
            "ring": fold_curl(),
            "pinky": fold_curl(),
        }
        thumb_ext = bool(rng.random() < 0.18)
    elif pose_name == "peace":
        v_spread = float(rng.uniform(0.9, 1.55))
        splays["index"] = math.radians(-13.0 * v_spread + rng.normal(0.0, 2.0))
        splays["middle"] = math.radians(7.0 * v_spread + rng.normal(0.0, 2.0))
        curls = {
            "index": ext_curl(),
            "middle": ext_curl(),
            "ring": fold_curl(),
            "pinky": fold_curl(),
        }
        thumb_ext = False
    elif pose_name == "three":
        curls = {
            "index": ext_curl(),
            "middle": ext_curl(),
            "ring": float(np.clip(ext_curl() + 0.04, 0.0, 0.36)),
            "pinky": fold_curl(),
        }
        thumb_ext = False
    elif pose_name == "rock":
        curls = {
            "index": ext_curl(),
            "middle": fold_curl(),
            "ring": fold_curl(),
            "pinky": ext_curl(),
        }
        thumb_ext = bool(rng.random() < 0.22)
    elif pose_name == "pinch":
        # Cover both real-world pinch styles: OK-sign pinch (55%) & precision mouse-click pinch (45%)
        ok_style = rng.random() < 0.55
        other_c = (
            float(np.clip(rng.normal(0.16, 0.09), 0.02, 0.42))
            if ok_style
            else float(np.clip(rng.normal(0.68, 0.10), 0.46, 0.88))
        )
        curls = {
            "index": 0.48,
            "middle": other_c,
            "ring": float(np.clip(other_c + rng.normal(0.03, 0.04), 0.02, 0.94)),
            "pinky": float(np.clip(other_c + rng.normal(0.05, 0.05), 0.02, 0.96)),
        }
        thumb_ext = True
    elif pose_name == "thumbs_up":
        curls = {k: fold_curl() for k in mcps}
        thumb_ext = True
    else:
        raise ValueError(f"Unknown gesture class: {pose_name}")

    inward = {"index": 0.08, "middle": 0.01, "ring": -0.05, "pinky": -0.11}
    finger_indices = [("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)]
    for fname, base_idx in finger_indices:
        pts3[base_idx] = mcps[fname]
        pip, dip, tip = _articulate_finger_3d(
            mcps[fname], bone_Specs[fname], splays[fname], curls[fname], inward[fname]
        )
        pts3[base_idx + 1] = pip
        pts3[base_idx + 2] = dip
        pts3[base_idx + 3] = tip

    # Thumb articulation (landmarks 1..4)
    pts3[1] = np.array([-0.125 * palm_w, -0.11 * palm_h, -0.03], dtype=np.float32)
    pts3[2] = np.array([-0.235 * palm_w, -0.245 * palm_h, -0.055], dtype=np.float32)
    if thumb_ext:
        abduct = math.radians(float(rng.uniform(34.0, 52.0)))
        pts3[3] = pts3[2] + np.array(
            [-0.14 * math.sin(abduct), -0.14 * math.cos(abduct), -0.02], dtype=np.float32
        ) * finger_scale
        pts3[4] = pts3[3] + np.array(
            [-0.12 * math.sin(abduct), -0.12 * math.cos(abduct), -0.015], dtype=np.float32
        ) * finger_scale
    else:
        # Folded across palm or tucked near index PIP/DIP
        tuck_across = float(rng.uniform(0.0, 1.0))
        pts3[3] = np.array(
            [(-0.17 + 0.06 * tuck_across) * palm_w, -0.34 * palm_h, -0.09], dtype=np.float32
        )
        pts3[4] = np.array(
            [(-0.07 + 0.11 * tuck_across) * palm_w, (-0.37 - 0.03 * tuck_across) * palm_h, -0.11],
            dtype=np.float32,
        )

    if pose_name == "pinch":
        # Arched anterior pinch loop where thumb tip (4) and index tip (8) meet
        meet = np.array(
            [
                (-0.21 + rng.normal(0.0, 0.022)) * palm_w,
                (-0.58 + rng.normal(0.0, 0.030)) * palm_h,
                -0.14 + rng.normal(0.0, 0.02),
            ],
            dtype=np.float32,
        )
        pts3[3] = 0.45 * pts3[2] + 0.55 * meet + np.array([-0.04, 0.03, -0.02], dtype=np.float32)
        pts3[4] = meet
        pts3[6] = pts3[5] + np.array([-0.03, -0.17 * finger_scale, -0.05], dtype=np.float32)
        pts3[7] = 0.45 * pts3[6] + 0.55 * meet + np.array([0.02, -0.05, -0.03], dtype=np.float32)
        gap = rng.normal(0.0, 0.014, size=3).astype(np.float32)
        pts3[8] = meet + gap

    if pose_name == "thumbs_up":
        # Sideways fist with thumb extended upward (-y)
        pts3[1] = np.array([-0.09 * palm_w, -0.14 * palm_h, -0.03], dtype=np.float32)
        pts3[2] = np.array([-0.21 * palm_w, -0.28 * palm_h, -0.04], dtype=np.float32)
        pts3[3] = np.array([-0.33 * palm_w, -0.39 * palm_h, -0.04], dtype=np.float32)
        pts3[4] = np.array([-0.45 * palm_w, -0.49 * palm_h, -0.04], dtype=np.float32)
        side_roll = float(rng.normal(54.0, 9.0))
        pts3 = pts3 @ _rot3d(0.0, 0.0, side_roll).T

    # Apply realistic 3D camera viewpoint variation (pitch, yaw, roll) + perspective projection
    pitch = float(rng.normal(0.0, 16.5))
    yaw = float(rng.normal(0.0, 19.5))
    roll = float(rng.uniform(-26.0, 26.0))
    pts3 = pts3 @ _rot3d(pitch, yaw, roll).T

    denom = np.clip(1.0 + 0.36 * pts3[:, 2:3], 0.60, 1.50)
    pts2 = pts3[:, :2] / denom

    # MediaPipe landmark estimation jitter (higher at fingertips & under partial self-occlusion)
    noise_sigma = float(rng.uniform(0.014, 0.034))
    joint_weights = np.ones((21, 1), dtype=np.float32)
    joint_weights[[4, 8, 12, 16, 20]] = 1.45
    pts2 = pts2 + (rng.normal(0.0, noise_sigma, size=(21, 2)).astype(np.float32) * joint_weights)

    return extract_normalized_features(pts2)


def ensure_baseline_dataset(
    csv_path: str | Path,
    samples_per_class: int = 160,
    force_regenerate: bool = False,
) -> Path:
    """Create a realistic baseline gestures.csv if missing (or when force_regenerate=True)."""
    csv_path = Path(csv_path)
    if not force_regenerate and csv_path.exists() and csv_path.stat().st_size > 200:
        return csv_path

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    rows: List[List] = []
    for label in GESTURE_CLASSES:
        for i in range(samples_per_class):
            feat = _make_hand_pose(label, rng=rng)
            if i % 2 == 1:
                feat = mirror_features(feat)
            rows.append([label] + [round(float(v), 6) for v in feat])

    header = ["label"] + [f"f{i}" for i in range(42)]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    return csv_path
