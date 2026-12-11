"""Real-time Invisibility Cloak: MediaPipe Selfie Segmentation + Hand/Forearm Masking + Fast Pyramid Fill."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np


def _normalized_pyramid_fill(img_s: np.ndarray, known_s: np.ndarray) -> np.ndarray:
    """Fast (<1 ms) multi-scale normalized pyramid extrapolation of `img_s` into `known_s == 0` holes."""
    w_mask = known_s.astype(np.float32)[..., np.newaxis]
    prem = img_s * w_mask

    levels_rgb = [prem]
    levels_w = [w_mask]
    cur_rgb, cur_w = prem, w_mask
    for target_w, target_h in ((48, 27), (16, 9), (4, 3), (1, 1)):
        cur_rgb = cv2.resize(cur_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        cur_w = cv2.resize(cur_w, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if cur_w.ndim == 2:
            cur_w = cur_w[..., np.newaxis]
        levels_rgb.append(cur_rgb)
        levels_w.append(cur_w)

    filled = levels_rgb[-1] / np.maximum(levels_w[-1], 1e-4)
    for lvl in range(len(levels_rgb) - 2, -1, -1):
        lh, lw = levels_rgb[lvl].shape[:2]
        up = cv2.resize(filled, (lw, lh), interpolation=cv2.INTER_LINEAR)
        loc_w = levels_w[lvl]
        loc_rgb = levels_rgb[lvl]
        valid = np.clip(loc_w * 4.0, 0.0, 1.0)
        loc_norm = loc_rgb / np.maximum(loc_w, 1e-4)
        filled = loc_norm * valid + up * (1.0 - valid)

    return cv2.GaussianBlur(filled, (5, 5), 0)


class InvisibilityCloak:
    """Erases the user (body, face, arms, and hands) from live webcam frames in real time."""

    def __init__(self, model_path: str | Path, enabled: bool = True) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Selfie segmenter model not found at {model_path}.")

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._last_timestamp_ms: int = 0

        self.enabled: bool = enabled
        # Full-res crisp background when explicitly captured or progressively updated
        self._locked_bg_full: Optional[np.ndarray] = None
        # Low-res progressive background memory (avoids expensive full-res scatter/gather)
        self._bg_small: Optional[np.ndarray] = None
        self._bg_full_cache: Optional[np.ndarray] = None
        self._known_small: Optional[np.ndarray] = None
        self._prev_mask_small: Optional[np.ndarray] = None
        self._countdown_deadline: Optional[float] = None

        self._seg_w: int = 256
        self._seg_h: int = 144

        self._dilate_cloak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._dilate_safe_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

    @property
    def has_locked_background(self) -> bool:
        return self._locked_bg_full is not None

    def reset_background(self) -> None:
        """Clear learned background buffer so progressive room learning restarts."""
        self._locked_bg_full = None
        self._bg_small = None
        self._bg_full_cache = None
        self._known_small = None
        self._prev_mask_small = None
        self._countdown_deadline = None

    def start_background_countdown(self, seconds: float = 3.0) -> None:
        """Start a brief countdown allowing the user to step aside and lock a 100% clean HD room frame."""
        self._countdown_deadline = time.monotonic() + max(0.5, seconds)

    def capture_background_frame(self, bgr_frame: np.ndarray) -> None:
        """Explicitly lock `bgr_frame` at full HD resolution as the empty-room background."""
        self._locked_bg_full = bgr_frame.copy()
        self._countdown_deadline = None

    def _predict_person_mask_small(self, small_bgr: np.ndarray) -> np.ndarray:
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)

        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms

        result = self._segmenter.segment_for_video(mp_img, now_ms)
        if not result.confidence_masks:
            return np.zeros((self._seg_h, self._seg_w), dtype=np.float32)
        raw = result.confidence_masks[0].numpy_view()
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        return np.array(raw, dtype=np.float32, copy=True)

    def _rasterize_hands_mask_small(self, hands: Optional[Iterable]) -> np.ndarray:
        """Build a low-res mask covering detected hands, fingers, wrists, and forearms/sleeves."""
        mask = np.zeros((self._seg_h, self._seg_w), dtype=np.float32)
        if not hands:
            return mask

        sw, sh = self._seg_w, self._seg_h
        for hand in hands:
            lms: Sequence[Tuple[float, float, float]] = getattr(hand, "landmarks", None) or []
            if len(lms) < 21:
                continue
            pts = np.array(
                [[int(p[0] * sw), int(p[1] * sh)] for p in lms], dtype=np.int32
            )
            span = max(
                12,
                int(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) * 0.45),
            )
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 1.0)
            cv2.polylines(mask, [hull], True, 1.0, thickness=span)
            for px, py in pts:
                cv2.circle(mask, (int(px), int(py)), max(6, span // 2), 1.0, -1)

            # Project wide forearm/sleeve cone from wrist toward bottom torso
            palm_c = pts[[5, 9, 13, 17]].mean(axis=0)
            wrist = pts[0].astype(np.float32)
            arm_dir = wrist - palm_c
            norm = float(np.linalg.norm(arm_dir))
            arm_unit = (arm_dir / norm) if norm > 1e-3 else np.array([0.0, 1.0], dtype=np.float32)
            arm_unit = 0.55 * arm_unit + np.array([0.0, 0.65], dtype=np.float32)
            arm_unit /= max(1e-3, float(np.linalg.norm(arm_unit)))
            elbow_pt = (wrist + arm_unit * (sh * 1.1)).astype(np.int32)
            cv2.line(
                mask,
                (int(wrist[0]), int(wrist[1])),
                (int(elbow_pt[0]), int(elbow_pt[1])),
                1.0,
                thickness=int(span * 1.75),
            )

        return mask

    def apply(self, bgr_frame: np.ndarray, hands: Optional[Iterable] = None) -> np.ndarray:
        """Composite `bgr_frame` so the segmented person + hands vanish into the room background."""
        now = time.monotonic()
        h, w = bgr_frame.shape[:2]

        # Handle active empty-room capture countdown
        if self._countdown_deadline is not None:
            remaining = self._countdown_deadline - now
            if remaining <= 0.0:
                self.capture_background_frame(bgr_frame)
            else:
                preview = bgr_frame.copy()
                banner = f"STEP ASIDE — Locking Clean HD Room BG in {remaining:.1f}s..."
                cv2.rectangle(preview, (18, h - 58), (w - 18, h - 16), (15, 23, 42), -1)
                cv2.rectangle(preview, (18, h - 58), (w - 18, h - 16), (56, 189, 248), 2)
                cv2.putText(
                    preview,
                    banner,
                    (32, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (248, 250, 252),
                    2,
                    cv2.LINE_AA,
                )
                return preview

        if not self.enabled:
            return bgr_frame

        small_bgr = cv2.resize(
            bgr_frame, (self._seg_w, self._seg_h), interpolation=cv2.INTER_AREA
        )
        person_small = self._predict_person_mask_small(small_bgr)
        hands_small = self._rasterize_hands_mask_small(hands)
        combined_small = np.maximum(person_small, hands_small)

        if self._prev_mask_small is None or self._prev_mask_small.shape != combined_small.shape:
            smooth_small = combined_small
        else:
            smooth_small = np.maximum(combined_small, 0.48 * self._prev_mask_small)
        self._prev_mask_small = smooth_small

        # Decide background image (full-HD locked background vs progressive + pyramid fill)
        if self._locked_bg_full is not None and self._locked_bg_full.shape[:2] == (h, w):
            clean_bg_u8 = self._locked_bg_full
        else:
            small_f = small_bgr.astype(np.float32)
            occupied_bg = cv2.dilate(
                (combined_small > 0.05).astype(np.uint8), self._dilate_safe_bg
            )
            safe_s = occupied_bg == 0

            if self._bg_small is None or self._bg_small.shape[:2] != (self._seg_h, self._seg_w):
                self._bg_small = small_f.copy()
                self._known_small = safe_s.copy()
                self._bg_full_cache = bgr_frame.copy()
            else:
                assert self._known_small is not None and self._bg_full_cache is not None
                if self._bg_full_cache.shape[:2] != (h, w):
                    self._bg_full_cache = bgr_frame.copy()

                newly_s = safe_s & (~self._known_small)
                if np.any(newly_s):
                    m3 = newly_s[..., np.newaxis]
                    self._bg_small = np.where(m3, small_f, self._bg_small)
                    self._known_small = self._known_small | newly_s

                steady_s = (safe_s & self._known_small)[..., np.newaxis]
                self._bg_small = np.where(
                    steady_s, 0.95 * self._bg_small + 0.05 * small_f, self._bg_small
                )

                # Update crisp full-res background wherever pixels are safely outside the person
                safe_full = cv2.resize(
                    safe_s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
                )
                cv2.copyTo(bgr_frame, safe_full, self._bg_full_cache)

            assert self._known_small is not None and self._bg_full_cache is not None
            if np.all(self._known_small):
                clean_bg_u8 = self._bg_full_cache
            else:
                if not np.any(self._known_small):
                    filled_s = cv2.GaussianBlur(small_f, (0, 0), sigmaX=12.0)
                else:
                    filled_s = _normalized_pyramid_fill(
                        self._bg_small, self._known_small.astype(np.float32)
                    )
                filled_u8 = cv2.resize(
                    np.clip(filled_s, 0, 255).astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
                clean_bg_u8 = self._bg_full_cache.copy()
                unk_full = cv2.resize(
                    (~self._known_small).astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST,
                )
                cv2.copyTo(filled_u8, unk_full, clean_bg_u8)

        # Build soft feathered invisibility alpha mask [0..1] (sensitive down to 0.05 for dark sleeves)
        alpha_small = np.clip((smooth_small - 0.05) / 0.22, 0.0, 1.0).astype(np.float32)
        alpha_small = cv2.dilate(alpha_small, self._dilate_cloak)
        alpha_small = cv2.GaussianBlur(alpha_small, (15, 15), 0)
        alpha_full = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
        inv_alpha_full = 1.0 - alpha_full

        # Fast C++ SIMD linear blend (~3.9 ms at 960x540)
        return cv2.blendLinear(clean_bg_u8, bgr_frame, alpha_full, inv_alpha_full)

    def close(self) -> None:
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None
