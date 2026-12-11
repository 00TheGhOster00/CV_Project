"""Generates clean, high-contrast reference pose illustrations for default HCI gestures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import math

from PIL import Image, ImageDraw, ImageFont

# Metadata for the 8 default gestures
DEFAULT_GESTURE_INFO: Dict[str, dict] = {
    "open_palm": {
        "title": "Open Palm",
        "cue": "All 5 fingers open",
        "fingers": [True, True, True, True, True],
    },
    "fist": {
        "title": "Fist",
        "cue": "All fingers closed",
        "fingers": [False, False, False, False, False],
    },
    "point": {
        "title": "Point",
        "cue": "Index finger up",
        "fingers": [False, True, False, False, False],
    },
    "peace": {
        "title": "Peace",
        "cue": "Index & Middle up",
        "fingers": [False, True, True, False, False],
    },
    "pinch": {
        "title": "Pinch",
        "cue": "Thumb & Index touch",
        "fingers": [True, True, True, True, True],
        "pinch": True,
    },
    "thumbs_up": {
        "title": "Thumbs Up",
        "cue": "Thumb up, fist closed",
        "fingers": [True, False, False, False, False],
        "thumbs_up": True,
    },
    "three": {
        "title": "Three",
        "cue": "Index, Middle, Ring up",
        "fingers": [False, True, True, True, False],
    },
    "rock": {
        "title": "Rock",
        "cue": "Index & Pinky up",
        "fingers": [False, True, False, False, True],
    },
}


def _draw_capsule(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    width: int,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int],
) -> None:
    """Draw a smooth rounded limb segment with outline."""
    r = width / 2.0
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        draw.ellipse((p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r), fill=fill, outline=outline, width=2)
        return
    nx, ny = -dy / length * r, dx / length * r
    poly = [
        (p1[0] + nx, p1[1] + ny),
        (p2[0] + nx, p2[1] + ny),
        (p2[0] - nx, p2[1] - ny),
        (p1[0] - nx, p1[1] - ny),
    ]
    draw.ellipse((p1[0] - r - 1, p1[1] - r - 1, p1[0] + r + 1, p1[1] + r + 1), fill=outline)
    draw.ellipse((p2[0] - r - 1, p2[1] - r - 1, p2[0] + r + 1, p2[1] + r + 1), fill=outline)
    draw.polygon(poly, fill=outline)
    # Inner fill
    r_in = max(1.0, r - 2.0)
    nx_i, ny_i = -dy / length * r_in, dx / length * r_in
    poly_in = [
        (p1[0] + nx_i, p1[1] + ny_i),
        (p2[0] + nx_i, p2[1] + ny_i),
        (p2[0] - nx_i, p2[1] - ny_i),
        (p1[0] - nx_i, p1[1] - ny_i),
    ]
    draw.ellipse((p1[0] - r_in, p1[1] - r_in, p1[0] + r_in, p1[1] + r_in), fill=fill)
    draw.ellipse((p2[0] - r_in, p2[1] - r_in, p2[0] + r_in, p2[1] + r_in), fill=fill)
    draw.polygon(poly_in, fill=fill)


def _render_gesture_icon(name: str, spec: dict, out_path: Path, size: int = 220) -> None:
    """Render a clean 2D hand pose illustration onto a warm dark studio card."""
    img = Image.new("RGBA", (size, size), (35, 35, 32, 255))
    draw = ImageDraw.Draw(img)

    # Colors: warm obsidian card, natural warm hand fill, dark espresso outline, terracotta accent
    skin = (238, 200, 170)
    skin_folded = (196, 156, 128)
    outline = (24, 22, 20)
    accent = (224, 108, 66)

    cx, cy = size * 0.52, size * 0.62

    if spec.get("thumbs_up"):
        # Sideways palm + vertical thumb
        palm_box = (cx - 34, cy - 30, cx + 38, cy + 36)
        _draw_capsule(draw, (cx + 2, cy - 16), (cx + 2, cy - 88), 22, skin, outline)
        draw.rounded_rectangle(palm_box, radius=18, fill=skin, outline=outline, width=3)
        # 4 curled horizontal knuckles
        for row_y in (-18, -3, 12, 26):
            _draw_capsule(draw, (cx - 26, cy + row_y), (cx + 12, cy + row_y), 13, skin_folded, outline)
    else:
        # Standard upright palm
        palm_poly = [
            (cx - 32, cy - 28),
            (cx + 32, cy - 28),
            (cx + 28, cy + 32),
            (cx - 26, cy + 32),
        ]
        draw.polygon(palm_poly, fill=skin, outline=outline)
        # Smooth rounded palm body
        draw.rounded_rectangle((cx - 33, cy - 30, cx + 33, cy + 34), radius=20, fill=skin, outline=outline, width=2)

        fingers: List[bool] = spec["fingers"]
        is_pinch = bool(spec.get("pinch"))

        # Thumb
        thumb_base = (cx - 28, cy + 8)
        if is_pinch:
            _draw_capsule(draw, thumb_base, (cx - 46, cy - 20), 17, skin, outline)
            _draw_capsule(draw, (cx - 46, cy - 20), (cx - 26, cy - 58), 16, skin, outline)
        elif fingers[0]:
            _draw_capsule(draw, thumb_base, (cx - 64, cy - 26), 17, skin, outline)
        else:
            _draw_capsule(draw, thumb_base, (cx - 10, cy - 6), 16, skin_folded, outline)

        # 4 main fingers: Index, Middle, Ring, Pinky
        bases = [(cx - 24, cy - 28), (cx - 8, cy - 32), (cx + 9, cy - 29), (cx + 25, cy - 24)]
        tips_ext = [(cx - 30, cy - 96), (cx - 8, cy - 106), (cx + 13, cy - 97), (cx + 33, cy - 80)]
        widths = [16, 16, 15, 14]

        for idx, (base, tip, w) in enumerate(zip(bases, tips_ext, widths)):
            extended = fingers[idx + 1]
            if is_pinch and idx == 0:
                # Index bends to touch thumb tip
                mid = (cx - 28, cy - 52)
                _draw_capsule(draw, base, mid, w, skin, outline)
                _draw_capsule(draw, mid, (cx - 26, cy - 58), w - 1, skin, outline)
                # Subtle highlight ring at pinch contact point
                draw.ellipse((cx - 36, cy - 68, cx - 16, cy - 48), outline=accent, width=3)
            elif extended:
                _draw_capsule(draw, base, tip, w, skin, outline)
            else:
                # Folded knuckle resting on upper palm
                _draw_capsule(draw, base, (base[0], base[1] + 22), w, skin_folded, outline)

    # Bottom caption strip
    draw.rectangle((0, size - 32, size, size), fill=(28, 28, 26, 255))
    draw.line((0, size - 32, size, size - 32), fill=(52, 52, 46, 255), width=1)
    try:
        font = ImageFont.truetype("segoeui.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    cue = spec["cue"]
    bbox = draw.textbbox((0, 0), cue, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((size - tw) / 2.0, size - 24), cue, fill=(214, 211, 203), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def ensure_gesture_icons(icons_dir: str | Path, force: bool = False) -> Dict[str, Path]:
    """Ensure all 8 default gesture reference PNGs exist and return {gesture_name: Path}."""
    icons_dir = Path(icons_dir)
    paths: Dict[str, Path] = {}
    for name, spec in DEFAULT_GESTURE_INFO.items():
        p = icons_dir / f"{name}.png"
        if force or not p.exists():
            _render_gesture_icon(name, spec, p)
        paths[name] = p
    return paths
