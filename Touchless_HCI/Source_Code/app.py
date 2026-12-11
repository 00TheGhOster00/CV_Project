"""Entry point for Touchless HCI Studio (Vision-Based Hand Gesture Recognition)."""

from __future__ import annotations

from pathlib import Path
import os
import sys

from PySide6.QtCore import QLibraryInfo
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow

# Prevent opencv-python on Linux from hijacking PySide6's Qt platform plugins
if "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow(base_dir=base_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
