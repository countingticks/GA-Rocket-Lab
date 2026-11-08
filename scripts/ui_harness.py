"""Offscreen UI harness used during development: builds the main window, drives it and saves screenshots."""
from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "windows")
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")  # 1:1 pixels, so screenshots match the requested window size
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication


def make_app(size=(1600, 900), fresh_settings=True):
    if fresh_settings:
        os.environ["GA_RLAB_SETTINGS_ORG"] = f"GARLabTest{int(time.time() * 1000)}"
    from ga_rocket_lab.ui.main_window import MainWindow
    from ga_rocket_lab.ui.theme import apply_theme

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.resize(*size)
    win.show()
    return app, win


def pump(app, seconds: float):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        time.sleep(0.01)


def shot(win, path: str):
    win.grab().save(path)
    print("saved", path)
