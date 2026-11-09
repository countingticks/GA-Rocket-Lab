"""Small shared widgets: buttons, pills, switches, fields, cards, toasts. No icons; no stylesheets (see style.qss)."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGraphicsOpacityEffect,
                               QHBoxLayout, QLabel, QMenu, QPushButton, QSlider, QSpinBox, QStyle, QWidget)

from . import theme


# ------------------------------------------------------------------------------------------------ factories
def button(text: str, variant: str = "", small: bool = False, tip: str = "") -> QPushButton:
    """Pill button. variant: "" (outline) | "primary" | "ghost" | "danger". Clicking never leaves a focus ring."""
    b = QPushButton(text)
    b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setFixedHeight(30 if small else 36)
    if variant:
        b.setProperty("variant", variant)
    if small:
        b.setProperty("dense", "true")
    if variant == "primary" and not small:
        b.setMinimumWidth(96)
    if tip:
        b.setToolTip(tip)
    return b


def label(text: str = "", role: str = "", tone: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if role:
        lab.setProperty("role", role)
    if tone:
        lab.setProperty("tone", tone)
    lab.setWordWrap(wrap)
    return lab


def set_tone(lab: QLabel, tone: str) -> None:
    theme.set_variant(lab, "tone", tone)


def make_menu(parent: QWidget | None = None) -> QMenu:
    m = QMenu(parent)
    m.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)
    m.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    return m


def divider() -> QFrame:
    f = QFrame()
    f.setObjectName("Divider")
    f.setFixedHeight(1)
    return f


class ElideLabel(QLabel):
    """Single-line label that elides on the right and keeps the full text as its tooltip."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.full = ""
        self.setMinimumWidth(10)
        if text:
            self.set_full(text)

    def set_full(self, text: str) -> None:
        self.full = text
        self.setToolTip(text)
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setFont(self.font())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   QFontMetrics(self.font()).elidedText(self.full, Qt.TextElideMode.ElideRight, self.width()))
        p.end()


class Card(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)


def fade_in(w: QWidget, ms: int = 150) -> None:
    """Fade a freshly shown widget in (opacity only)."""
    eff = QGraphicsOpacityEffect(w)
    w.setGraphicsEffect(eff)
    anim = QPropertyAnimation(eff, b"opacity", w)
    anim.setDuration(ms)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.finished.connect(lambda: w.setGraphicsEffect(None))
    anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)


# ------------------------------------------------------------------------------------------------ pills
class Pills(QFrame):
    """Segmented control. ``buttons[i]`` are checkable pills; ``selected(i)`` fires on user clicks."""

    selected = Signal(int)

    def __init__(self, labels: list[str], small: bool = False, tips: list[str] | None = None) -> None:
        super().__init__()
        self.setObjectName("PillTrack")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        h = 26 if small else 30  # button height; the track adds 3 px (2 px small) on each side
        if small:
            self.setProperty("dense", "true")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2 if small else 3, 2 if small else 3, 2 if small else 3, 2 if small else 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons: list[QPushButton] = []
        for i, t in enumerate(labels):
            b = QPushButton(t)
            b.setCheckable(True)
            b.setProperty("pill", "true")
            if small:
                b.setProperty("dense", "true")
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFixedHeight(h)
            if tips and tips[i]:
                b.setToolTip(tips[i])
            self.group.addButton(b, i)
            lay.addWidget(b)
            self.buttons.append(b)
        self.setFixedHeight(h + (4 if small else 6))
        if self.buttons:
            self.buttons[0].setChecked(True)
        self.group.idClicked.connect(self.selected.emit)

    def set_index(self, i: int) -> None:
        if 0 <= i < len(self.buttons):
            self.buttons[i].setChecked(True)

    def index(self) -> int:
        return max(0, self.group.checkedId())

    def set_item_enabled(self, i: int, on: bool, tip: str = "") -> None:
        self.buttons[i].setEnabled(on)
        self.buttons[i].setToolTip("" if on else tip)


# ------------------------------------------------------------------------------------------------ check box / switch
class CheckBox(QCheckBox):
    """Painted checkbox ("box", with a tick) or toggle ("switch"). ``locked`` keeps it readable but inert."""

    def __init__(self, kind: str = "box", fill: str | None = None) -> None:
        super().__init__()
        self.kind = kind
        self.fill = fill
        self.locked = False
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(34, 20) if kind == "switch" else self.setFixedSize(16, 16)

    def sizeHint(self):  # noqa: N802
        return self.size()

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)  # the whole painted shape, not just the style's indicator rect

    def set_locked(self, on: bool) -> None:
        self.locked = on
        self.setCursor(Qt.CursorShape.ArrowCursor if on else Qt.CursorShape.PointingHandCursor)
        self.update()

    def set_fill(self, color: str | None) -> None:
        self.fill = color
        self.update()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if not self.locked:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if not self.locked:
            super().mouseReleaseEvent(e)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if not self.locked:
            super().keyPressEvent(e)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dim = not self.isEnabled() or self.locked
        p.setOpacity(0.5 if dim else 1.0)
        on = self.isChecked()
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        hover = self.underMouse() and not dim
        if self.kind == "switch":
            on_col = theme.qc(self.fill or theme.INK_2)
            p.setPen(QPen(on_col if on else theme.qc(theme.LINE_2 if not hover else theme.INK_4), 1))
            p.setBrush(on_col if on else theme.qc(theme.FIELD))
            p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
            d = 12.0
            x = r.right() - 3 - d if on else r.left() + 3
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qc(theme.BG if on else theme.INK_3))
            p.drawEllipse(QRectF(x, r.center().y() - d / 2, d, d))
        else:
            on_col = theme.qc(self.fill or theme.INK_2)
            p.setPen(QPen(on_col if on else theme.qc(theme.LINE_2 if not hover else theme.INK_4), 1))
            p.setBrush(on_col if on else theme.qc(theme.FIELD))
            p.drawRoundedRect(r, 5, 5)
            if on:
                p.setPen(QPen(theme.qc(theme.BG), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                c = r.center()
                p.drawPolyline(QPolygonF([QPointF(c.x() - 3.2, c.y() + 0.2), QPointF(c.x() - 0.8, c.y() + 2.6),
                                          QPointF(c.x() + 3.4, c.y() - 2.4)]))
        if self.hasFocus() and self.focusPolicy() != Qt.FocusPolicy.NoFocus:
            p.setOpacity(1.0)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(theme.qc(theme.FOCUS), 2))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6 if self.kind == "box" else 10, 6 if self.kind == "box" else 10)
        p.end()


# ------------------------------------------------------------------------------------------------ fields
class Spin(QSpinBox):
    """Integer field without arrows. The wheel only edits while the field has focus (so scrolling the drawer is safe)."""

    def __init__(self) -> None:
        super().__init__()
        self.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setKeyboardTracking(False)
        self.setFixedHeight(34)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.lineEdit().setTextMargins(10, 0, 10, 0)

    def wheelEvent(self, e) -> None:  # noqa: N802
        if self.hasFocus() and not self.isReadOnly():
            super().wheelEvent(e)
        else:
            e.ignore()


class DSpin(QDoubleSpinBox):
    def __init__(self) -> None:
        super().__init__()
        self.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setKeyboardTracking(False)
        self.setFixedHeight(34)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.lineEdit().setTextMargins(10, 0, 10, 0)

    def wheelEvent(self, e) -> None:  # noqa: N802
        if self.hasFocus() and not self.isReadOnly():
            super().wheelEvent(e)
        else:
            e.ignore()


class Combo(QComboBox):
    """Combo box with a drawn chevron. ``locked`` shows the value as plain text and ignores input."""

    def __init__(self) -> None:
        super().__init__()
        self.locked = False
        self.setFixedHeight(34)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_locked(self, on: bool) -> None:
        self.locked = on
        self.setCursor(Qt.CursorShape.ArrowCursor if on else Qt.CursorShape.PointingHandCursor)
        self.update()

    def isReadOnly(self) -> bool:  # noqa: N802
        return self.locked

    def wheelEvent(self, e) -> None:  # noqa: N802
        e.ignore()

    def showPopup(self) -> None:  # noqa: N802
        if not self.locked:
            super().showPopup()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if not self.locked:
            super().keyPressEvent(e)

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self.locked:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(theme.qc(theme.INK_3 if self.isEnabled() else theme.INK_4), 1.5, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        cx, cy = self.width() - 17, self.height() / 2
        p.drawPolyline(QPolygonF([QPointF(cx - 3.5, cy - 1.5), QPointF(cx, cy + 2), QPointF(cx + 3.5, cy - 1.5)]))
        p.end()



class Slider(QSlider):
    """Horizontal slider drawn by hand: 4 px rail, 16 px INK knob (QSS groove styling is unreliable under Fusion)."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setFixedHeight(34)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        hl = self.style().pixelMetric(QStyle.PixelMetric.PM_SliderLength, None, self)
        span = max(1, self.width() - hl)
        pos = QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), self.value(), span)
        cx, cy = hl / 2 + pos, self.height() / 2
        dim = not self.isEnabled()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qc(theme.FIELD))
        p.drawRoundedRect(QRectF(0, cy - 2, self.width(), 4), 2, 2)
        p.setBrush(theme.qc(theme.INK_4 if dim else theme.INK_3))
        p.drawRoundedRect(QRectF(0, cy - 2, cx, 4), 2, 2)
        p.setBrush(theme.qc(theme.INK_4 if dim else theme.INK))
        p.drawEllipse(QPointF(cx, cy), 8, 8)
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(theme.qc(theme.FOCUS), 2))
            p.drawEllipse(QPointF(cx, cy), 10, 10)
        p.end()


FPS = 50  # LunarLander runs at 50 steps per second


def steps_text(steps: int) -> str:
    return f"{steps} steps · {steps / FPS:g} s"


class StepSlider(QWidget):
    """Max episode steps: a slider in steps of 50 (200-1000) with a mono readout `600 steps · 12 s`."""

    changed = Signal()
    LO, HI, STEP = 200, 1000, 50

    def __init__(self, readout_width: int = 112) -> None:
        super().__init__()
        self.locked = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.slider = Slider()
        self.slider.setRange(self.LO // self.STEP, self.HI // self.STEP)
        self.slider.setValue(self.HI // self.STEP)
        self.readout = label(steps_text(self.HI), "mono")
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.readout.setMinimumWidth(readout_width)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.readout)
        self.slider.valueChanged.connect(self._moved)

    def _moved(self, _v: int) -> None:
        self.readout.setText(steps_text(self.value()))
        self.changed.emit()

    def value(self) -> int:
        return int(self.slider.value()) * self.STEP

    def set_value(self, steps: int) -> None:
        self.slider.setValue(max(self.LO, min(self.HI, int(round(steps / self.STEP) * self.STEP))) // self.STEP)

    def set_locked(self, locked: bool) -> None:
        """Locked = read-only text: the slider is hidden and the readout left-aligned."""
        self.locked = locked
        self.slider.setVisible(not locked)
        self.readout.setAlignment((Qt.AlignmentFlag.AlignLeft if locked else Qt.AlignmentFlag.AlignRight)
                                  | Qt.AlignmentFlag.AlignVCenter)


# ------------------------------------------------------------------------------------------------ toasts
class Toasts:
    """One toast at a time, bottom-centre of the window, 4 s."""

    def __init__(self, host: QWidget, lift=None) -> None:
        self.host = host
        self.lift = lift or (lambda: 0)  # extra bottom offset, e.g. above a floating card
        self.lab = QLabel(host)
        self.lab.setObjectName("Toast")
        self.lab.setFixedHeight(34)
        self.lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lab.hide()
        self.timer = QTimer(host)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.lab.hide)

    def show(self, text: str, error: bool = False, ms: int = 4000) -> None:
        theme.set_variant(self.lab, "error", "true" if error else "false")
        self.lab.setText(text)
        self.lab.adjustSize()
        self.lab.setFixedWidth(self.lab.sizeHint().width() + 8)
        self.reposition()
        self.lab.show()
        self.lab.raise_()
        fade_in(self.lab)
        self.timer.start(ms)

    def reposition(self) -> None:
        self.lab.move((self.host.width() - self.lab.width()) // 2, self.host.height() - self.lab.height() - 28 - self.lift())

    def visible_text(self) -> str:
        return self.lab.text() if self.lab.isVisible() else ""


class HeaderBar(QWidget):
    """56 px header: left widget, centre widget (always centred), right widget (right-aligned)."""

    def __init__(self, left: QWidget, centre: QWidget, right: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Root")
        self.setFixedHeight(56)
        self.left, self.centre, self.right = left, centre, right
        for w in (left, centre, right):
            w.setParent(self)

    def layout_zones(self) -> None:
        w, h = self.width(), self.height()
        for wd, x in ((self.left, 20), (self.centre, None), (self.right, None)):
            sh = wd.sizeHint()
            if wd is self.left:
                px = 20
            elif wd is self.centre:
                px = (w - sh.width()) // 2
            else:
                px = w - 20 - sh.width()
            wd.setGeometry(px, (h - sh.height()) // 2, sh.width(), sh.height())

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.layout_zones()

    def showEvent(self, e) -> None:  # noqa: N802
        self.layout_zones()
