"""Entry point for Touchless HCI Studio (Vision-Based Hand Gesture Recognition)."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    app = QApplication(sys.argv)
    window = MainWindow(base_dir=base_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
