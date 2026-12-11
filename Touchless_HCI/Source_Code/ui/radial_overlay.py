"""Transparent Always-On-Top Floating Radial Command Wheel HUD."""

from __future__ import annotations

import math
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from core.hci_controller import RADIAL_ACTIONS


class RadialOverlayWindow(QWidget):
    """Frameless transparent overlay displaying a futuristic 6-sector Radial Command Wheel."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.resize(440, 440)

        self.selected_idx: int = -1
        self.hover_progress: float = 0.0

    def update_state(self, visible: bool, selected_idx: int, progress: float) -> None:
        self.selected_idx = selected_idx
        self.hover_progress = progress
        if visible:
            if not self.isVisible():
                screen = self.screen()
                if screen is not None:
                    geo = screen.availableGeometry()
                    self.move(
                        geo.center().x() - self.width() // 2,
                        geo.center().y() - self.height() // 2,
                    )
                self.show()
            self.update()
        elif self.isVisible():
            self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        cx, cy = self.width() / 2.0, self.height() / 2.0
        outer_r = 185.0
        inner_r = 62.0
        n = len(RADIAL_ACTIONS)
        step_deg = 360.0 / n

        for idx, action in enumerate(RADIAL_ACTIONS):
            # Qt angles start at 3 o'clock and go counter-clockwise; screen coords have +y down
            center_angle_deg = idx * step_deg
            start_deg = -(center_angle_deg + step_deg / 2.0)
            span_deg = step_deg

            is_sel = idx == self.selected_idx
            fill = QColor(56, 189, 248, 200) if is_sel else QColor(15, 23, 42, 205)
            border = QColor(125, 211, 252, 255) if is_sel else QColor(71, 85, 105, 180)

            path = QPainterPath()
            outer_rect = QRectF(cx - outer_r, cy - outer_r, outer_r * 2, outer_r * 2)
            inner_rect = QRectF(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2)

            path.arcMoveTo(outer_rect, start_deg)
            path.arcTo(outer_rect, start_deg, span_deg)
            path.arcTo(inner_rect, start_deg + span_deg, -span_deg)
            path.closeSubpath()

            painter.setBrush(fill)
            painter.setPen(QPen(border, 2.0 if is_sel else 1.2))
            painter.drawPath(path)

            # Label positioned along mid-radius
            rad = math.radians(center_angle_deg)
            label_r = (outer_r + inner_r) / 2.0
            lx = cx + label_r * math.cos(rad)
            ly = cy + label_r * math.sin(rad)

            painter.setPen(QColor(248, 250, 252) if is_sel else QColor(203, 213, 225))
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold if is_sel else QFont.DemiBold))
            text_rect = QRectF(lx - 52, ly - 18, 104, 36)
            painter.drawText(text_rect, Qt.AlignCenter | Qt.TextWordWrap, action["label"])

        # Center Hub
        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(QColor(56, 189, 248, 220), 2.0))
        painter.drawEllipse(QPointF(cx, cy), inner_r - 6, inner_r - 6)

        # Hover Hold Progress Arc
        if self.hover_progress > 0.01:
            arc_rect = QRectF(cx - inner_r + 2, cy - inner_r + 2, (inner_r - 2) * 2, (inner_r - 2) * 2)
            painter.setPen(QPen(QColor(52, 211, 153), 4.5))
            painter.drawArc(arc_rect, 90 * 16, int(-self.hover_progress * 360 * 16))

        painter.setPen(QColor(226, 232, 240))
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        hub_text = RADIAL_ACTIONS[self.selected_idx]["hint"] if 0 <= self.selected_idx < n else "POINT"
        painter.drawText(QRectF(cx - 46, cy - 18, 92, 36), Qt.AlignCenter, hub_text)
