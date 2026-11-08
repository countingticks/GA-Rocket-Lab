"""Dark theme: colour tokens (SPEC 6.2) and Fusion palette."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

BG = "#14161A"
PANEL = "#1C1F24"
SURFACE = "#23272E"
BORDER = "#2F343C"
TEXT = "#E6E8EB"
MUTED = "#9AA3AD"
ACCENT = "#FF8C1A"
ELITE = "#5AB0FF"
OK = "#3DDC84"
BAD = "#FF5A5A"
WARN = "#FFD84D"
CROWD = "#FFFFFF"  # drawn at 35% alpha
TERRAIN_FILL = "#3A3F47"
TERRAIN_LINE = "#6B7380"

SERIES_COLORS = ["#FF8C1A", "#5AB0FF", "#3DDC84", "#C77DFF", "#FFD84D", "#FF5A9E"]


def qc(hex_color: str, alpha: float = 1.0) -> QColor:
    c = QColor(hex_color)
    c.setAlphaF(alpha)
    return c


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, qc(PANEL))
    pal.setColor(QPalette.ColorRole.WindowText, qc(TEXT))
    pal.setColor(QPalette.ColorRole.Base, qc(SURFACE))
    pal.setColor(QPalette.ColorRole.AlternateBase, qc(PANEL))
    pal.setColor(QPalette.ColorRole.Text, qc(TEXT))
    pal.setColor(QPalette.ColorRole.Button, qc(SURFACE))
    pal.setColor(QPalette.ColorRole.ButtonText, qc(TEXT))
    pal.setColor(QPalette.ColorRole.ToolTipBase, qc(SURFACE))
    pal.setColor(QPalette.ColorRole.ToolTipText, qc(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, qc(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, qc("#14161A"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, qc(MUTED))
    pal.setColor(QPalette.ColorRole.Link, qc(ELITE))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, qc("#5F6670"))
    app.setPalette(pal)
    f = QFont("Segoe UI", 10)
    app.setFont(f)
    app.setStyleSheet(
        f"QToolTip {{ color: {TEXT}; background: {SURFACE}; border: 1px solid {BORDER}; padding: 4px; }}"
        f"QScrollBar:vertical {{ background: {PANEL}; width: 10px; }}"
        f"QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}"
        f"QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}"
        f"QMenu::item:disabled {{ color: #5F6670; }}"
    )
