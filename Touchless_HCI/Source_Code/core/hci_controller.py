"""Creative HCI Controller: Bimanual Modes, Smooth Virtual Mouse, Air Canvas, Media & Radial HUD."""

from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple
import time

import cv2
import numpy as np

from core.dynamic_gestures import DynamicEvent, DynamicGestureTracker
from core.features import compute_pinch_ratio
from core.hand_tracker import DetectedHand

try:
    import pyautogui

    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0
    HAS_PYAUTOGUI = True
except Exception:
    pyautogui = None
    HAS_PYAUTOGUI = False

IS_LINUX = sys.platform.startswith("linux")
IS_WAYLAND = bool(os.environ.get("WAYLAND_DISPLAY")) or os.environ.get("XDG_SESSION_TYPE") == "wayland"
HAS_WPCTL = shutil.which("wpctl") is not None
HAS_PACTL = shutil.which("pactl") is not None
HAS_PLAYERCTL = shutil.which("playerctl") is not None
HAS_NIRI = shutil.which("niri") is not None and os.environ.get("XDG_CURRENT_DESKTOP", "").lower() == "niri"


MODES = ["PRESENTATION", "MOUSE", "MEDIA", "AIR_CANVAS", "RADIAL_MENU"]

RADIAL_ACTIONS = [
    {"id": "screenshot", "label": "Screenshot", "hint": "PrtSc"},
    {"id": "mute", "label": "Mute Audio", "hint": "Vol X"},
    {"id": "switch_app", "label": "Switch App", "hint": "Alt+Tab"},
    {"id": "play_pause", "label": "Play / Pause", "hint": "Space"},
    {"id": "clear_canvas", "label": "Clear Canvas", "hint": "Reset"},
    {"id": "sleep", "label": "Sleep Clutch", "hint": "Pause"},
]


@dataclass
class HCIStateSnapshot:
    """Snapshot passed to the Desktop UI & Floating Radial Overlay each frame."""

    mode: str = "PRESENTATION"
    awake: bool = True
    execute_os_actions: bool = True
    last_action: str = "System Ready — Show Open Palm to Wake"
    last_dynamic: str = ""
    hold_label: str = ""
    hold_progress: float = 0.0
    radial_open: bool = False
    radial_selected_idx: int = -1
    radial_hover_progress: float = 0.0
    canvas_color_name: str = "Cyan"
    cursor_norm: Optional[Tuple[float, float]] = None
    toggle_cloak_requested: bool = False


class HCIController:
    """Orchestrates bimanual and single-hand touchless interaction with safety clutches."""

    def __init__(self, execute_os_actions: bool = True) -> None:
        self.mode: str = "PRESENTATION"
        self.awake: bool = True
        self.execute_os_actions: bool = execute_os_actions
        self.dynamic_tracker = DynamicGestureTracker()

        self._last_action: str = "Ready (Presentation Mode)"
        self._last_dynamic: str = ""
        self._last_action_time: float = 0.0

        # Smooth virtual mouse state (EMA)
        self._ema_x: Optional[float] = None
        self._ema_y: Optional[float] = None
        self._ema_alpha: float = 0.28
        self._pinch_active: bool = False

        # Per-key Hold-to-confirm state: key -> (start_time, last_seen_time)
        self._holds: Dict[str, Tuple[float, float]] = {}
        self._hold_duration: float = 0.45
        self._hold_grace_sec: float = 0.25

        # Air Canvas state (stored as BGR image initialized lazily to frame size)
        self.canvas: Optional[np.ndarray] = None
        self._prev_draw_pt: Optional[Tuple[int, int]] = None
        self._palette = [
            ("Cyan", (255, 220, 40)),
            ("Emerald", (110, 235, 110)),
            ("Rose", (130, 90, 255)),
            ("Amber", (40, 190, 255)),
        ]
        self._color_idx: int = 0
        self._last_color_switch: float = 0.0

        # Radial menu hover confirm
        self._radial_hover_idx: int = -1
        self._radial_hover_start: float = 0.0
        self._radial_cooldown_until: float = 0.0

        # Volume control throttle
        self._last_vol_time: float = 0.0
        self._peace_cooldown_until: float = 0.0

        self._screen_w, self._screen_h = self._get_screen_size()
        self.on_screenshot_requested: Optional[Callable[[], None]] = None
        self.on_camera_off_requested: Optional[Callable[[], None]] = None

    @staticmethod
    def _get_screen_size() -> Tuple[int, int]:
        if HAS_PYAUTOGUI:
            try:
                w, h = pyautogui.size()
                return int(w), int(h)
            except Exception:
                pass
        return 1920, 1080

    def set_mode(self, mode: str) -> None:
        """Manually switch HCI mode from UI or bimanual left-hand selector."""
        if mode in MODES and mode != self.mode:
            self.mode = mode
            self._prev_draw_pt = None
            self._pinch_active = False
            self._last_action = f"Switched to {mode.replace('_', ' ').title()} Mode"

    def set_awake(self, awake: bool) -> None:
        """Toggle Wake / Sleep safety clutch."""
        if self.awake != awake:
            self.awake = awake
            self._prev_draw_pt = None
            self._last_action = "System AWAKE" if awake else "System SLEEPING (Clutch Engaged)"

    def clear_canvas(self) -> None:
        """Clear Air Canvas strokes."""
        if self.canvas is not None:
            self.canvas.fill(0)
        self._prev_draw_pt = None
        self._last_action = "Air Canvas Cleared"

    @staticmethod
    def _spawn_bg(cmd: List[str]) -> bool:
        try:
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception:
            return False

    def _run_os_key(self, *keys: str) -> None:
        if not self.execute_os_actions:
            return

        if IS_LINUX and len(keys) == 1:
            k = keys[0].lower()
            if k == "volumeup":
                if HAS_WPCTL and self._spawn_bg(["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", "5%+"]):
                    return
                if HAS_PACTL and self._spawn_bg(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+5%"]):
                    return
            elif k == "volumedown":
                if HAS_WPCTL and self._spawn_bg(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "5%-"]):
                    return
                if HAS_PACTL and self._spawn_bg(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-5%"]):
                    return
            elif k == "volumemute":
                if HAS_WPCTL and self._spawn_bg(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"]):
                    return
                if HAS_PACTL and self._spawn_bg(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"]):
                    return
            elif k == "playpause":
                if HAS_PLAYERCTL and self._spawn_bg(["playerctl", "play-pause"]):
                    return
            elif k == "nexttrack":
                if HAS_PLAYERCTL and self._spawn_bg(["playerctl", "next"]):
                    return
            elif k == "prevtrack":
                if HAS_PLAYERCTL and self._spawn_bg(["playerctl", "previous"]):
                    return
            elif k == "printscreen" and HAS_NIRI:
                # App callback already saves a PNG snapshot; avoid blocking interactive portal UI
                return

        if IS_LINUX and keys == ("alt", "tab") and HAS_NIRI:
            if self._spawn_bg(["niri", "msg", "action", "focus-window-previous"]):
                return

        if HAS_PYAUTOGUI:
            try:
                if len(keys) == 1:
                    pyautogui.press(keys[0])
                else:
                    pyautogui.hotkey(*keys)
            except Exception:
                pass

    def _run_os_click(self, button: str = "left") -> None:
        if self.execute_os_actions and HAS_PYAUTOGUI:
            try:
                pyautogui.click(button=button)
            except Exception:
                pass

    def _move_os_mouse(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        # Active box [0.18, 0.82] mapped to full screen for comfortable reach
        mapped_x = float(np.clip((norm_x - 0.18) / 0.64, 0.0, 1.0))
        mapped_y = float(np.clip((norm_y - 0.18) / 0.64, 0.0, 1.0))

        if self._ema_x is None:
            self._ema_x, self._ema_y = mapped_x, mapped_y
        else:
            self._ema_x = self._ema_alpha * mapped_x + (1.0 - self._ema_alpha) * self._ema_x
            self._ema_y = self._ema_alpha * mapped_y + (1.0 - self._ema_alpha) * self._ema_y

        if self.execute_os_actions and HAS_PYAUTOGUI:
            try:
                pyautogui.moveTo(
                    int(self._ema_x * (self._screen_w - 1)),
                    int(self._ema_y * (self._screen_h - 1)),
                )
            except Exception:
                pass

        return self._ema_x, self._ema_y

    def _update_hold(self, key: str, now: float, duration: float | None = None) -> float:
        """Return progress [0..1] for `key`; resets automatically if not refreshed within grace window."""
        target = duration if duration is not None else self._hold_duration
        prev = self._holds.get(key)
        if prev is None or (now - prev[1]) > self._hold_grace_sec:
            self._holds[key] = (now, now)
            return 0.0
        start_t = prev[0]
        self._holds[key] = (start_t, now)
        elapsed = now - start_t
        return float(min(1.0, elapsed / max(0.05, target)))

    def _reset_hold(self, key: Optional[str] = None) -> None:
        if key is None:
            self._holds.clear()
        else:
            self._holds.pop(key, None)

    @staticmethod
    def _set_hold_feedback(snapshot: HCIStateSnapshot, label: str, prog: float) -> None:
        if prog >= snapshot.hold_progress:
            snapshot.hold_label = label
            snapshot.hold_progress = prog

    def _trigger_radial_action(self, action_id: str) -> None:
        if action_id == "screenshot":
            self._run_os_key("printscreen")
            if self.on_screenshot_requested:
                self.on_screenshot_requested()
            self._last_action = "Radial Action: Screenshot Captured"
        elif action_id == "mute":
            self._run_os_key("volumemute")
            self._last_action = "Radial Action: Audio Mute Toggled"
        elif action_id == "switch_app":
            self._run_os_key("alt", "tab")
            self._last_action = "Radial Action: Switched Application"
        elif action_id == "play_pause":
            self._run_os_key("playpause")
            self._last_action = "Radial Action: Play / Pause"
        elif action_id == "clear_canvas":
            self.clear_canvas()
        elif action_id == "sleep":
            self.set_awake(False)
            self.set_mode("PRESENTATION")

    def process(
        self, hands: List[DetectedHand], frame: np.ndarray, now: Optional[float] = None
    ) -> HCIStateSnapshot:
        """Process detected hands, apply bimanual/single-hand rules, and draw Air Canvas if active."""
        now = now if now is not None else time.monotonic()
        h, w = frame.shape[:2]
        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

        snapshot = HCIStateSnapshot(
            mode=self.mode,
            awake=self.awake,
            execute_os_actions=self.execute_os_actions,
            last_action=self._last_action,
            last_dynamic=self._last_dynamic,
            canvas_color_name=self._palette[self._color_idx][0],
        )

        if not hands:
            self._prev_draw_pt = None
            self._reset_hold()
            self._blend_canvas(frame)
            return snapshot

        # Global Peace-sign shortcut: toggle Invisibility Cloak from any hand or mode
        if now >= self._peace_cooldown_until and any(
            hd.predicted_gesture == "peace" and hd.gesture_confidence >= 0.70 for hd in hands
        ):
            prog = self._update_hold("peace_cloak_toggle", now, 0.35)
            self._set_hold_feedback(snapshot, "Hold Peace -> Disappear / Reappear", prog)
            if prog >= 1.0:
                self._prev_draw_pt = None
                self._reset_hold("peace_cloak_toggle")
                self._peace_cooldown_until = now + 1.2
                self._last_action = "Toggled Invisibility Cloak (Peace Sign)"
                snapshot.last_action = self._last_action
                snapshot.toggle_cloak_requested = True
                return snapshot

        # Identify Left & Right hands (or fallback primary hand)
        left_hand = next((hd for hd in hands if hd.handedness == "Left"), None)
        right_hand = next((hd for hd in hands if hd.handedness == "Right"), None)
        primary_hand = right_hand or left_hand or hands[0]

        # Bimanual Mode Selector when both hands are visible
        if left_hand and right_hand and left_hand.gesture_confidence >= 0.65:
            lg = left_hand.predicted_gesture
            if lg == "fist":
                prog = self._update_hold("sleep_clutch", now, 0.50)
                self._set_hold_feedback(snapshot, "Hold Fist -> Sleep Clutch", prog)
                if prog >= 1.0:
                    self.set_awake(False)
                    self._reset_hold("sleep_clutch")
            elif lg == "open_palm" and not self.awake:
                prog = self._update_hold("wake_clutch", now, 0.40)
                self._set_hold_feedback(snapshot, "Hold Palm -> Wake Up", prog)
                if prog >= 1.0:
                    self.set_awake(True)
                    self._reset_hold("wake_clutch")
            elif self.awake:
                mode_map = {
                    "three": "PRESENTATION",
                    "point": "MOUSE",
                    "thumbs_up": "MEDIA",
                    "rock": "AIR_CANVAS",
                    "open_palm": "RADIAL_MENU",
                }
                if lg in mode_map:
                    self.set_mode(mode_map[lg])

            # Two-hand dynamic Zoom
            if self.awake:
                dyn = self.dynamic_tracker.update_two_hands(
                    left_hand.palm_xy, right_hand.palm_xy, now
                )
                if dyn:
                    self._last_dynamic = dyn.name
                    if dyn.name == "ZOOM_IN":
                        self._run_os_key("ctrl", "+")
                        self._last_action = "Two-Hand Dynamic: Zoom In"
                    elif dyn.name == "ZOOM_OUT":
                        self._run_os_key("ctrl", "-")
                        self._last_action = "Two-Hand Dynamic: Zoom Out"

        # Single-hand Wake/Sleep shortcut using hold
        if len(hands) == 1 and primary_hand.gesture_confidence >= 0.72:
            if not self.awake and primary_hand.predicted_gesture == "open_palm":
                prog = self._update_hold("wake_single", now, 0.55)
                self._set_hold_feedback(snapshot, "Hold Palm -> Wake System", prog)
                if prog >= 1.0:
                    self.set_awake(True)
                    self._reset_hold("wake_single")
            elif self.awake and primary_hand.predicted_gesture == "fist" and self.mode != "AIR_CANVAS":
                prog = self._update_hold("sleep_single", now, 0.85)
                self._set_hold_feedback(snapshot, "Hold Fist -> Sleep Clutch", prog)
                if prog >= 1.0:
                    self.set_awake(False)
                    self._reset_hold("sleep_single")

        if not self.awake:
            self._blend_canvas(frame)
            snapshot.mode = self.mode
            snapshot.awake = self.awake
            snapshot.last_action = self._last_action
            snapshot.last_dynamic = self._last_dynamic
            return snapshot

        # Dynamic single-hand swipes (active in Presentation / Media)
        dyn_single = self.dynamic_tracker.update_single_hand(
            primary_hand.handedness, primary_hand.palm_xy, now
        )
        if dyn_single and self.mode in ("PRESENTATION", "MEDIA"):
            self._last_dynamic = dyn_single.name
            if self.mode == "PRESENTATION":
                if dyn_single.name == "SWIPE_RIGHT":
                    self._run_os_key("right")
                    self._last_action = "Presentation: Next Slide (Swipe Right)"
                elif dyn_single.name == "SWIPE_LEFT":
                    self._run_os_key("left")
                    self._last_action = "Presentation: Previous Slide (Swipe Left)"
                elif dyn_single.name == "SWIPE_UP":
                    self._run_os_key("f5")
                    self._last_action = "Presentation: Start Slideshow (F5)"
                elif dyn_single.name == "SWIPE_DOWN":
                    self._run_os_key("esc")
                    self._last_action = "Presentation: Exit Slideshow (ESC)"
            elif self.mode == "MEDIA":
                if dyn_single.name == "SWIPE_RIGHT":
                    self._run_os_key("nexttrack")
                    self._last_action = "Media: Next Track"
                elif dyn_single.name == "SWIPE_LEFT":
                    self._run_os_key("prevtrack")
                    self._last_action = "Media: Previous Track"

        # Mode-specific active interactions on primary hand
        g = primary_hand.predicted_gesture
        conf = primary_hand.gesture_confidence
        pinch_ratio = compute_pinch_ratio(primary_hand.landmarks)

        if self.mode == "PRESENTATION":
            self._prev_draw_pt = None
            if conf >= 0.72 and now - self._last_action_time > 0.75:
                if g == "point":
                    prog = self._update_hold("next_slide", now, 0.35)
                    self._set_hold_feedback(snapshot, "Hold Point -> Next Slide", prog)
                    if prog >= 1.0:
                        self._run_os_key("right")
                        self._last_action = "Presentation: Next Slide"
                        self._last_action_time = now
                        self._reset_hold("next_slide")
                elif g == "thumbs_up":
                    prog = self._update_hold("play_toggle", now, 0.45)
                    self._set_hold_feedback(snapshot, "Hold Thumbs Up -> Start/Pause", prog)
                    if prog >= 1.0:
                        self._run_os_key("space")
                        self._last_action = "Presentation: Space / Toggle"
                        self._last_action_time = now
                        self._reset_hold("play_toggle")

        elif self.mode == "MOUSE":
            self._prev_draw_pt = None
            cursor_xy = self._move_os_mouse(*primary_hand.index_xy)
            snapshot.cursor_norm = cursor_xy
            if pinch_ratio < 0.26:
                if not self._pinch_active:
                    self._pinch_active = True
                    self._run_os_click("left")
                    self._last_action = "Mouse: Left Click (Pinch)"
            else:
                self._pinch_active = False

            if g == "three" and conf >= 0.78 and now - self._last_action_time > 0.9:
                self._run_os_click("right")
                self._last_action = "Mouse: Right Click"
                self._last_action_time = now

        elif self.mode == "MEDIA":
            self._prev_draw_pt = None
            if g == "thumbs_up" and conf >= 0.72 and now - self._last_action_time > 1.0:
                self._run_os_key("playpause")
                self._last_action = "Media: Play / Pause"
                self._last_action_time = now
            elif now - self._last_vol_time > 0.16:
                if pinch_ratio < 0.28 or (g == "pinch" and pinch_ratio < 0.36):
                    self._run_os_key("volumedown")
                    self._last_action = f"Media: Volume Down (Pinch={pinch_ratio:.2f})"
                    self._last_vol_time = now
                elif g == "point" and conf >= 0.68:
                    self._run_os_key("volumeup")
                    self._last_action = f"Media: Volume Up (Point)"
                    self._last_vol_time = now
                elif g == "three" and conf >= 0.75 and now - self._last_action_time > 0.9:
                    self._run_os_key("volumemute")
                    self._last_action = "Media: Mute Toggled"
                    self._last_action_time = now

        elif self.mode == "AIR_CANVAS":
            ix = int(primary_hand.index_xy[0] * w)
            iy = int(primary_hand.index_xy[1] * h)
            color_name, bgr = self._palette[self._color_idx]

            if g == "point":
                if self._prev_draw_pt is not None:
                    cv2.line(self.canvas, self._prev_draw_pt, (ix, iy), bgr, 5, cv2.LINE_AA)
                self._prev_draw_pt = (ix, iy)
                self._last_action = f"Air Canvas: Drawing ({color_name})"
            elif g == "pinch" and now - self._last_color_switch > 0.8:
                self._prev_draw_pt = None
                self._color_idx = (self._color_idx + 1) % len(self._palette)
                self._last_color_switch = now
                self._last_action = f"Air Canvas: Color -> {self._palette[self._color_idx][0]}"
            elif g == "open_palm":
                self._prev_draw_pt = None
                prog = self._update_hold("clear_canvas", now, 0.75)
                self._set_hold_feedback(snapshot, "Hold Open Palm -> Clear Canvas", prog)
                if prog >= 1.0:
                    self.clear_canvas()
                    self._reset_hold("clear_canvas")
            else:
                self._prev_draw_pt = None

        elif self.mode == "RADIAL_MENU":
            self._prev_draw_pt = None
            snapshot.radial_open = True
            # Compute angle from frame center (0.5, 0.5) to primary hand's index fingertip
            dx = primary_hand.index_xy[0] - 0.5
            dy = primary_hand.index_xy[1] - 0.5
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > 0.08 and now >= self._radial_cooldown_until:
                angle = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
                sector = int((angle + 30.0) // 60.0) % len(RADIAL_ACTIONS)
                snapshot.radial_selected_idx = sector
                if self._radial_hover_idx != sector:
                    self._radial_hover_idx = sector
                    self._radial_hover_start = now
                elapsed = now - self._radial_hover_start
                prog = float(min(1.0, elapsed / 0.65))
                snapshot.radial_hover_progress = prog
                # Trigger when held or pinched on a slice
                if prog >= 1.0 or (pinch_ratio < 0.25 and elapsed > 0.15):
                    act = RADIAL_ACTIONS[sector]
                    self._trigger_radial_action(act["id"])
                    self._radial_cooldown_until = now + 1.0
                    self._radial_hover_idx = -1
                    snapshot.radial_hover_progress = 0.0
            else:
                self._radial_hover_idx = -1

        self._blend_canvas(frame)
        snapshot.mode = self.mode
        snapshot.awake = self.awake
        snapshot.last_action = self._last_action
        snapshot.last_dynamic = self._last_dynamic
        snapshot.canvas_color_name = self._palette[self._color_idx][0]
        return snapshot

    def _blend_canvas(self, frame: np.ndarray) -> None:
        if self.canvas is None:
            return
        mask = np.any(self.canvas > 0, axis=2)
        frame[mask] = cv2.addWeighted(frame, 0.25, self.canvas, 0.85, 0)[mask]
