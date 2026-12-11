"""Sliding-window dynamic trajectory recognizer for Air-Swipes and Two-Hand Zoom."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple
import math


@dataclass
class DynamicEvent:
    """Represents a recognized dynamic motion gesture."""

    name: str  # e.g., SWIPE_LEFT, SWIPE_RIGHT, SWIPE_UP, SWIPE_DOWN, ZOOM_IN, ZOOM_OUT
    magnitude: float


class DynamicGestureTracker:
    """Tracks recent palm positions over a short time window to detect directional swipes & zoom."""

    def __init__(
        self,
        window_size: int = 12,
        swipe_threshold: float = 0.17,
        max_duration_sec: float = 0.55,
        cooldown_sec: float = 0.85,
    ) -> None:
        self.window_size = window_size
        self.swipe_threshold = swipe_threshold
        self.max_duration_sec = max_duration_sec
        self.cooldown_sec = cooldown_sec

        self._trails: Dict[str, Deque[Tuple[float, float, float]]] = {
            "Left": deque(maxlen=window_size),
            "Right": deque(maxlen=window_size),
        }
        self._zoom_history: Deque[Tuple[float, float]] = deque(maxlen=10)
        self._last_trigger_time: float = 0.0

    def reset(self) -> None:
        """Clear motion buffers."""
        for trail in self._trails.values():
            trail.clear()
        self._zoom_history.clear()

    def update_single_hand(
        self, handedness: str, palm_xy: Tuple[float, float], timestamp: float
    ) -> Optional[DynamicEvent]:
        """Record palm position and detect directional swipes."""
        trail = self._trails.setdefault(handedness, deque(maxlen=self.window_size))
        trail.append((palm_xy[0], palm_xy[1], timestamp))

        if len(trail) < 6:
            return None
        if timestamp - self._last_trigger_time < self.cooldown_sec:
            return None

        x0, y0, t0 = trail[0]
        x1, y1, t1 = trail[-1]
        dt = t1 - t0
        if dt <= 0.05 or dt > self.max_duration_sec:
            return None

        dx = x1 - x0
        dy = y1 - y0
        abs_dx = abs(dx)
        abs_dy = abs(dy)

        # Require clear dominant axis motion
        if abs_dx >= self.swipe_threshold and abs_dx > abs_dy * 1.65:
            self._last_trigger_time = timestamp
            trail.clear()
            name = "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"
            return DynamicEvent(name=name, magnitude=abs_dx)

        if abs_dy >= self.swipe_threshold * 0.9 and abs_dy > abs_dx * 1.65:
            self._last_trigger_time = timestamp
            trail.clear()
            name = "SWIPE_DOWN" if dy > 0 else "SWIPE_UP"
            return DynamicEvent(name=name, magnitude=abs_dy)

        return None

    def update_two_hands(
        self,
        left_xy: Tuple[float, float],
        right_xy: Tuple[float, float],
        timestamp: float,
    ) -> Optional[DynamicEvent]:
        """Detect two-hand pinch/spread gestures for Zoom In / Zoom Out."""
        dist = math.hypot(right_xy[0] - left_xy[0], right_xy[1] - left_xy[1])
        self._zoom_history.append((dist, timestamp))

        if len(self._zoom_history) < 8:
            return None
        if timestamp - self._last_trigger_time < self.cooldown_sec:
            return None

        d0, t0 = self._zoom_history[0]
        d1, t1 = self._zoom_history[-1]
        dt = t1 - t0
        if dt <= 0.08 or dt > 0.7:
            return None

        delta = d1 - d0
        if abs(delta) >= 0.14:
            self._last_trigger_time = timestamp
            self._zoom_history.clear()
            name = "ZOOM_IN" if delta > 0 else "ZOOM_OUT"
            return DynamicEvent(name=name, magnitude=abs(delta))

        return None
