"""Settings drawer overlay (UI_SPEC §4): scrim + a 360 px panel that slides in over the left of the body."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QParallelAnimationGroup, QPoint, QPropertyAnimation, QVariantAnimation, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QFrame, QGraphicsDropShadowEffect, QVBoxLayout, QWidget

from . import theme
from .control_panel import ControlPanel

DRAWER_W = 360
INSET = 12
HEADER_H = 56
DURATION = 200


class _Scrim(QWidget):
    def __init__(self, drawer: "SettingsDrawer") -> None:
        super().__init__(drawer)
        self.drawer = drawer
        self.level = 0.0  # 0..1, animated

    def set_level(self, v: float) -> None:
        self.level = float(v)
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, int(115 * self.level)))  # 45% at full level
        p.end()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self.drawer.close_drawer()


class SettingsDrawer(QWidget):
    """Covers the area under the header. Hidden when closed (so it never blocks input)."""

    def __init__(self, parent: QWidget, panel: ControlPanel) -> None:
        super().__init__(parent)
        self.panel = panel
        self._open = False
        self.scrim = _Scrim(self)
        self.frame = QFrame(self)
        self.frame.setObjectName("Drawer")
        self.frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        shadow = QGraphicsDropShadowEffect(self.frame)
        shadow.setBlurRadius(48)
        shadow.setOffset(0, 24)
        shadow.setColor(QColor(0, 0, 0, 90))
        self.frame.setGraphicsEffect(shadow)
        lay = QVBoxLayout(self.frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(panel)
        panel.close_requested.connect(self.close_drawer)
        self.anim = QParallelAnimationGroup(self)
        self._slide = QPropertyAnimation(self.frame, b"pos", self)
        self._fade = QVariantAnimation(self)
        self._fade.valueChanged.connect(self.scrim.set_level)
        for a in (self._slide, self._fade):
            a.setDuration(DURATION)
            a.setEasingCurve(QEasingCurve.Type.OutCubic)
            self.anim.addAnimation(a)
        self.anim.finished.connect(self._anim_done)
        self.hide()

    @property
    def is_open(self) -> bool:
        return self._open

    # ---- geometry ----------------------------------------------------------------------------------
    def reposition(self) -> None:
        p = self.parentWidget()
        if p is None:
            return
        self.setGeometry(0, HEADER_H, p.width(), max(0, p.height() - HEADER_H))
        self.scrim.setGeometry(self.rect())
        h = max(200, self.height() - 2 * INSET + 4)
        self.frame.setFixedSize(DRAWER_W, min(h, self.height() - INSET - 8))
        if self.anim.state() != QParallelAnimationGroup.State.Running:
            self.frame.move(self._rest_pos() if self._open else QPoint(-DRAWER_W - 40, 8))

    def _rest_pos(self) -> QPoint:
        return QPoint(INSET, 8)

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.reposition()

    # ---- open / close ------------------------------------------------------------------------------
    def open_drawer(self) -> None:
        if self._open:
            return
        self._open = True
        self.reposition()
        self.show()
        self.raise_()
        self._slide.setStartValue(QPoint(-DRAWER_W - 40, 8))
        self._slide.setEndValue(self._rest_pos())
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self.anim.start()

    def close_drawer(self) -> None:
        if not self._open:
            return
        self._open = False
        self._slide.setStartValue(self.frame.pos())
        self._slide.setEndValue(QPoint(-DRAWER_W - 40, 8))
        self._fade.setStartValue(self.scrim.level)
        self._fade.setEndValue(0.0)
        self.anim.start()

    def set_open_immediately(self, on: bool) -> None:
        self.anim.stop()
        self._open = on
        self.reposition()
        self.scrim.set_level(1.0 if on else 0.0)
        self.frame.move(self._rest_pos() if on else QPoint(-DRAWER_W - 40, 8))
        self.setVisible(on)
        if on:
            self.raise_()

    def _anim_done(self) -> None:
        if not self._open:
            self.hide()
