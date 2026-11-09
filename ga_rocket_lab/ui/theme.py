"""Design tokens (docs/ui-redesign/UI_SPEC.md §2), fonts and the one application stylesheet.

All styling lives in ``style.qss`` (a template filled from the tokens below) and is applied exactly once by
:func:`apply_theme`. Widgets pick a variant with a dynamic property (see :func:`set_variant`); there are no
per-widget stylesheets anywhere in the UI.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QWidget

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent

# surfaces — pure neutral greys, only lightness moves
BG = "#171717"
SURFACE = "#212121"
SURFACE_2 = "#2C2C2C"
FIELD = "#141414"
FIELD_CHANGED = "#211B18"  # FIELD with a 6% FLARE tint (QSS cannot stack a translucent tint on the inset)
SCENE = "#0F0F0F"
# translucent whites: (r, g, b, alpha 0-255)
LINE = (255, 255, 255, 18)  # 0.07
LINE_2 = (255, 255, 255, 31)  # 0.12
HOVER = (255, 255, 255, 13)  # 0.05
FOCUS = (245, 245, 245, 115)  # 0.45

# text
INK = "#F5F5F5"
INK_2 = "#B4B4B4"
INK_3 = "#8E8E8E"
INK_4 = "#5E5E5E"

# meaning
FLARE = "#E58B4E"
GOOD = "#7DBE96"
BAD = "#D9776B"

# world
GROUND = "#262626"
GROUND_EDGE = "#444444"

# champions / compared runs / experiment variants only, in this order
SERIES = ["#E58B4E", "#8FB3D9", "#8CC7A6", "#C2A8E0", "#D9C77F", "#D99BB8"]

# island model (sim view tint, Progress chart thin lines): a muted categorical set, used only when there are 2+ islands
ISLANDS = ["#8FA3B8", "#9DB38F", "#B8A27F", "#A895B8", "#B88F9A", "#7FB0AB", "#B3B07F", "#8E8FBA"]

# opaque equivalents for libraries that cannot take rgba (matplotlib, pyqtgraph)
LINE_HEX = "#2A2A2A"
LINE_2_HEX = "#383838"

SANS = "Geist"
MONO = "Geist Mono"
FONTS_OK = False


def qc(color: str | tuple, alpha: float | None = None) -> QColor:
    """QColor from a hex string or an (r, g, b, a255) tuple; ``alpha`` (0..1) overrides the alpha channel."""
    if isinstance(color, tuple):
        c = QColor(*color)
    else:
        c = QColor(color)
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


def rgba(color: str | tuple, alpha: float | None = None) -> str:
    """QSS colour string."""
    c = qc(color, alpha)
    return f"rgba({c.red()},{c.green()},{c.blue()},{c.alpha()})"


def load_fonts() -> bool:
    """Register the bundled Geist / Geist Mono TTFs. Falls back to Segoe UI / Consolas (with a warning)."""
    global SANS, MONO, FONTS_OK
    loaded: list[str] = []
    for ttf in sorted((HERE / "fonts").glob("*.ttf")):
        fid = QFontDatabase.addApplicationFont(str(ttf))
        if fid < 0:
            log.warning("could not load font %s", ttf.name)
        else:
            loaded.extend(QFontDatabase.applicationFontFamilies(fid))
    families = set(loaded)
    if "Geist" in families and "Geist Mono" in families:
        SANS, MONO, FONTS_OK = "Geist", "Geist Mono", True
    else:
        log.warning("Geist fonts unavailable (%s); falling back to Segoe UI / Consolas", sorted(families))
        SANS, MONO, FONTS_OK = "Segoe UI", "Consolas", False
    return FONTS_OK


def sans(px: int, weight: int = 400) -> QFont:
    f = QFont(SANS)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    return f


def mono(px: int, weight: int = 400, spacing_pct: float | None = None) -> QFont:
    f = QFont(MONO)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    if spacing_pct is not None:
        f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, spacing_pct)
    return f


def set_variant(w: QWidget, name: str, value: str) -> None:
    """Change a dynamic property used by a ``[name="value"]`` selector and re-polish the widget."""
    if w.property(name) == value:
        return
    w.setProperty(name, value)
    st = w.style()
    st.unpolish(w)
    st.polish(w)
    w.update()


def render_qss() -> str:
    text = (HERE / "style.qss").read_text(encoding="utf-8")
    tokens = {
        "BG": BG, "SURFACE": SURFACE, "SURFACE_2": SURFACE_2, "FIELD": FIELD, "SCENE": SCENE,
        "LINE": rgba(LINE), "LINE_2": rgba(LINE_2), "HOVER": rgba(HOVER), "FOCUS": rgba(FOCUS),
        "INK": INK, "INK_2": INK_2, "INK_3": INK_3, "INK_4": INK_4,
        "FLARE": FLARE, "GOOD": GOOD, "BAD": BAD,
        "FLARE_BORDER": rgba(FLARE, 0.55), "FLARE_TINT": rgba(FLARE, 0.06), "FIELD_CHANGED": FIELD_CHANGED,
        "SANS": SANS, "MONO": MONO,
    }
    return re.sub(r"\{\{(\w+)\}\}", lambda m: tokens[m.group(1)], text)


def apply_theme(app: QApplication) -> None:
    load_fonts()
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, qc(BG))
    pal.setColor(QPalette.ColorRole.WindowText, qc(INK))
    pal.setColor(QPalette.ColorRole.Base, qc(FIELD))
    pal.setColor(QPalette.ColorRole.AlternateBase, qc(SURFACE))
    pal.setColor(QPalette.ColorRole.Text, qc(INK))
    pal.setColor(QPalette.ColorRole.Button, qc(SURFACE))
    pal.setColor(QPalette.ColorRole.ButtonText, qc(INK))
    pal.setColor(QPalette.ColorRole.ToolTipBase, qc(SURFACE_2))
    pal.setColor(QPalette.ColorRole.ToolTipText, qc(INK))
    pal.setColor(QPalette.ColorRole.Highlight, qc(SURFACE_2))
    pal.setColor(QPalette.ColorRole.HighlightedText, qc(INK))
    pal.setColor(QPalette.ColorRole.PlaceholderText, qc(INK_4))
    pal.setColor(QPalette.ColorRole.Link, qc(INK_2))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, qc(INK_4))
    app.setPalette(pal)
    app.setFont(sans(13))
    app.setStyleSheet(render_qss())  # the single stylesheet application
