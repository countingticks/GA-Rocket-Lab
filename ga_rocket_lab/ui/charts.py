"""pyqtgraph charts, themed (UI_SPEC §5.3): Progress (click = replay), Diversity and the Runs-page comparison chart."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolTip, QVBoxLayout, QWidget

from ..ga.history import ConfigChange, GenerationStats
from . import theme

pg.setConfigOptions(antialias=True, foreground=theme.INK_4)

SOLVED = 200.0


def _pen(color, width: float = 1.0, style=Qt.PenStyle.SolidLine, alpha: float | None = None) -> QPen:
    p = QPen(theme.qc(color, alpha), width)
    p.setStyle(style)
    p.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setCosmetic(True)
    return p


def _dash(color, width: float, alpha: float, dash=(2, 5)) -> QPen:
    p = QPen(theme.qc(color, alpha), width)
    p.setStyle(Qt.PenStyle.CustomDashLine)
    p.setDashPattern(list(dash))
    p.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setCosmetic(True)
    return p


def sync_restart_lines(pi, lines: list, stats: list[GenerationStats]) -> None:
    """Subtle vertical hairlines (INK_4, low alpha) at the generations that started from a partial restart."""
    gens = [s.gen for s in stats if getattr(s, "restart", 0)]
    if gens == [ln.value() for ln in lines]:
        return
    for ln in lines:
        pi.removeItem(ln)
    lines.clear()
    for g in gens:
        ln = pg.InfiniteLine(pos=g, angle=90, pen=_pen(theme.INK_4, 1, alpha=0.35))
        ln.setZValue(-3)
        pi.addItem(ln, ignoreBounds=True)
        lines.append(ln)


class LegendRow(QWidget):
    """`Best  Average  Solved` row above the plot: short line swatches + 12 px INK_3 text."""

    def __init__(self, items: list[tuple[str, str, bool]] | None = None) -> None:
        super().__init__()
        self.items: list[tuple[str, str, bool]] = []
        self.setFixedHeight(22)
        self.set_items(items or [])

    def set_items(self, items: list[tuple[str, str, bool]]) -> None:
        """items: (text, colour, dashed)."""
        self.items = items
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(theme.sans(12))
        fm = p.fontMetrics()
        x = 12.0
        n = max(1, len(self.items))
        budget = max(40, (self.width() - 24) // n - 36)  # per item text width, so long run names are elided
        for text, color, dashed in self.items:
            text = fm.elidedText(text, Qt.TextElideMode.ElideRight, budget)
            pen = QPen(theme.qc(color, 0.7 if dashed else 1.0), 2)
            if dashed:
                pen.setStyle(Qt.PenStyle.CustomDashLine)
                pen.setDashPattern([1, 3])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            y = self.height() / 2
            p.drawLine(QPointF(x, y), QPointF(x + 14, y))
            p.setPen(theme.qc(theme.INK_3))
            p.drawText(QPointF(x + 20, y + fm.ascent() / 2 - 1), text)
            x += 20 + fm.horizontalAdvance(text) + 16
        p.end()


def make_plot() -> pg.PlotWidget:
    """A bare plot: transparent, no frame, no axis titles, mono 11 INK_4 tick labels."""
    pw = pg.PlotWidget()
    pw.setBackground(theme.qc(theme.SURFACE))  # same as the card, so the plot looks transparent
    pw.setFrameShape(pw.Shape.NoFrame)
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(False, False)
    pw.hideButtons()
    pi = pw.getPlotItem()
    pi.setContentsMargins(0, 0, 0, 0)
    pi.hideAxis("top")
    pi.hideAxis("right")
    pi.showGrid(x=False, y=False)
    f = theme.mono(11)
    for ax in ("left", "bottom"):
        a = pi.getAxis(ax)
        a.setPen(QPen(Qt.PenStyle.NoPen))
        a.setTextPen(theme.qc(theme.INK_4))
        a.setStyle(tickFont=f, tickLength=0, tickTextOffset=6)
    pi.getAxis("left").setWidth(34)
    pi.getAxis("bottom").setHeight(22)
    pi.vb.setDefaultPadding(0)
    return pw


def _hline(pi: pg.PlotItem, y: float, alpha: float) -> pg.InfiniteLine:
    ln = pg.InfiniteLine(pos=y, angle=0, pen=_pen("#FFFFFF", 1, alpha=alpha))
    ln.setZValue(-5)
    pi.addItem(ln, ignoreBounds=True)
    return ln


class _ChartBase(QWidget):
    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.plot = make_plot()
        lay.addWidget(self.plot, 1)
        self.empty = QLabel("No data yet")
        self.empty.setProperty("role", "empty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.empty, 1)

    def _set_empty(self, on: bool) -> None:
        """Without data the plot (axes, grid) is replaced by the centred hint."""
        self.empty.setVisible(on)
        self.plot.setVisible(not on)


class FitnessChart(_ChartBase):
    """Progress: Best (FLARE) and Average (INK_4) per generation, solve line, parameter-change markers."""

    gen_clicked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        pi = self.plot.getPlotItem()
        self.details = False
        for y, a in ((-200, 0.04), (0, 0.08), (200, 0.04)):
            _hline(pi, y, a)
        self.solved = pg.InfiniteLine(pos=SOLVED, angle=0, pen=_dash(theme.GOOD, 1, 0.5))
        self.solved.setZValue(-4)
        pi.addItem(self.solved, ignoreBounds=True)
        self.c_worst = pi.plot(pen=_pen(theme.INK_4, 1, alpha=0.6))
        self.c_ever = pi.plot(pen=_dash(theme.INK_2, 1.2, 0.8, (2, 3)))
        self.c_mean = pi.plot(pen=_pen(theme.INK_4, 1.5))
        self.c_best = pi.plot(pen=_pen(theme.FLARE, 1.75))
        self.c_val = pi.plot(pen=None, symbol="o", symbolSize=5, symbolBrush=theme.qc(theme.GOOD), symbolPen=None)
        self.dot = pg.ScatterPlotItem(size=7, brush=theme.qc(theme.FLARE), pen=None)
        pi.addItem(self.dot)
        for c in (self.c_worst, self.c_ever, self.c_val):
            c.setVisible(False)
        self.cross = pg.InfiniteLine(angle=90, pen=_pen("#FFFFFF", 1, alpha=0.18))
        self.cross.setVisible(False)
        pi.addItem(self.cross, ignoreBounds=True)
        self._markers: list[tuple[pg.InfiniteLine, pg.TextItem]] = []
        self._restart_lines: list[pg.InfiniteLine] = []
        self._isl_curves: list = []  # island model: one thin line per island (its best), created on demand
        self.n_islands = 1
        self._stats: list[GenerationStats] = []
        self._changes: list[ConfigChange] = []
        self.clickable = False
        self.plot.setYRange(-300, 330, padding=0)
        pi.getAxis("left").setTicks([[(-200, "−200"), (0, "0"), (200, "200")]])
        pi.setLimits(yMin=-1e9)
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.set_stats([])

    # ---- data ------------------------------------------------------------------------------------
    def clear(self) -> None:
        self.set_stats([])
        self.set_changes([])

    def set_details(self, on: bool) -> None:
        self.details = on
        self.c_worst.setVisible(on)
        self.c_ever.setVisible(on)
        self.c_val.setVisible(on)
        self.set_stats(self._stats)

    def set_stats(self, stats: list[GenerationStats]) -> None:
        self._stats = stats
        pi = self.plot.getPlotItem()
        self._set_empty(not stats)
        sync_restart_lines(pi, self._restart_lines, stats)
        n = len(stats)
        x = np.array([s.gen for s in stats], dtype=float)
        best = np.array([s.best for s in stats], dtype=float)
        mean = np.array([s.mean for s in stats], dtype=float)
        self.c_mean.setData(x, mean)
        self.c_best.setData(x, best)
        self._set_island_curves(stats, x)
        if n:
            self.dot.setData([x[-1]], [best[-1]])
        else:
            self.dot.setData([], [])
        if self.details:
            self.c_worst.setData(x, np.array([s.worst for s in stats], dtype=float))
            self.c_ever.setData(x, np.array([s.best_ever for s in stats], dtype=float))
            v = np.array([s.val_score for s in stats], dtype=float)
            ok = ~np.isnan(v)
            self.c_val.setData(x[ok], v[ok])
        # The Y range follows Best/Average only (never worst), 8% padding, at least [-300, 330].
        lo, hi = -300.0, 330.0
        if n:
            vals = np.concatenate([best, mean])
            vals = vals[np.isfinite(vals)]
            if len(vals):
                vlo, vhi = float(vals.min()), float(vals.max())
                pad = 0.08 * max(1.0, vhi - vlo)
                lo, hi = min(lo, vlo - pad), max(hi, vhi + pad)
        self.y_range = (lo, hi)
        last = max(1, n - 1)
        self.plot.setXRange(0, last, padding=0.02)
        self.plot.setYRange(lo, hi, padding=0)
        pi.getAxis("bottom").setTicks([[(0, "0"), (last, str(n - 1 if n else 0))]])
        self._place_markers(last)

    def _set_island_curves(self, stats: list[GenerationStats], x: np.ndarray) -> None:
        """Island model: a thin, muted line per island for its best fitness (hidden with a single population)."""
        pi = self.plot.getPlotItem()
        rows = [[float(v) for v in s.isl_best.split(";")] if getattr(s, "isl_best", "") else [] for s in stats]
        k = max((len(r) for r in rows), default=0)
        self.n_islands = k if k > 1 else 1
        while len(self._isl_curves) < (k if k > 1 else 0):
            c = pi.plot(pen=_pen(theme.ISLANDS[len(self._isl_curves) % len(theme.ISLANDS)], 1, alpha=0.6))
            c.setZValue(-1)  # under the global Best and Average
            self._isl_curves.append(c)
        for j, c in enumerate(self._isl_curves):
            if j < k and k > 1:
                c.setData(x, np.array([r[j] if j < len(r) else np.nan for r in rows], dtype=float))
                c.setVisible(True)
            else:
                c.setVisible(False)

    y_range: tuple[float, float] = (-300.0, 330.0)

    def _place_markers(self, last: int) -> None:
        """Marker labels sit right of their line, or left of it near the right edge so they are never clipped."""
        lo, hi = self.y_range
        for i, ((_ln, txt), ch) in enumerate(zip(self._markers, self._changes)):
            right = ch.gen <= 0.6 * last
            txt.setAnchor((0, 0) if right else (1, 0))
            # three staggered levels so neighbouring labels do not overlap
            txt.setPos(ch.gen + (0.01 if right else -0.01) * last, hi - 6 - (i % 3) * 0.055 * (hi - lo))

    def set_changes(self, changes: list[ConfigChange]) -> None:
        pi = self.plot.getPlotItem()
        for ln, txt in self._markers:
            pi.removeItem(ln)
            pi.removeItem(txt)
        self._markers = []
        self._changes = list(changes)
        for i, ch in enumerate(changes):
            ln = pg.InfiniteLine(pos=ch.gen, angle=90, pen=_dash(theme.INK_4, 1, 1.0, (2, 4)))
            txt = pg.TextItem(ch.label().replace("→", " → "), color=theme.qc(theme.INK_3), anchor=(0, 0))
            txt.setFont(theme.mono(11))
            pi.addItem(ln, ignoreBounds=True)
            pi.addItem(txt, ignoreBounds=True)
            self._markers.append((ln, txt))
        self._place_markers(max(1, len(self._stats) - 1))

    # ---- interaction ---------------------------------------------------------------------------------
    def _gen_at(self, scene_pos) -> int | None:
        if not self._stats or not self.plot.sceneBoundingRect().contains(scene_pos):
            return None
        vb = self.plot.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        i = int(round(vb.mapSceneToView(scene_pos).x()))
        return i if 0 <= i < len(self._stats) else None

    def _hover(self, pos) -> None:
        i = self._gen_at(pos)
        if i is None:
            self.cross.setVisible(False)
            return
        self.cross.setValue(i)
        self.cross.setVisible(True)
        s = self._stats[i]
        QToolTip.showText(self.plot.mapToGlobal(self.plot.mapFromScene(pos)),
                          f"Generation {s.gen} · best {s.best:.1f} · average {s.mean:.1f}", self.plot)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self.cross.setVisible(False)
        super().leaveEvent(e)

    def _clicked(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton or not self.clickable:
            return
        i = self._gen_at(ev.scenePos())
        if i is not None:
            self.gen_clicked.emit(i)

    def set_clickable(self, on: bool) -> None:
        self.clickable = on
        self.plot.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)

    def click_generation(self, gen: int) -> None:
        """Programmatic equivalent of clicking the chart at ``gen`` (used by tests)."""
        if self.clickable and 0 <= gen < len(self._stats):
            self.gen_clicked.emit(gen)


class DiversityChart(_ChartBase):
    """Gene std per generation (INK_2). σ shows only with Menu → View → Chart details."""

    def __init__(self) -> None:
        super().__init__()
        pi = self.plot.getPlotItem()
        self.curve = pi.plot(pen=_pen(theme.INK_2, 1.75))
        self.sigma_curve = pi.plot(pen=_dash(theme.FLARE, 1.2, 0.8, (3, 3)))
        self.sigma_curve.setVisible(False)
        self.details = False
        self._restart_lines: list[pg.InfiniteLine] = []
        self._stats: list[GenerationStats] = []
        self.set_stats([])

    def set_details(self, on: bool) -> None:
        self.details = on
        self.set_stats(self._stats)

    def set_stats(self, stats: list[GenerationStats]) -> None:
        self._stats = stats
        self._set_empty(not stats)
        sync_restart_lines(self.plot.getPlotItem(), self._restart_lines, stats)
        x = np.array([s.gen for s in stats], dtype=float)
        y = np.array([s.diversity_std for s in stats], dtype=float)
        self.curve.setData(x, y)
        pi = self.plot.getPlotItem()
        n = len(stats)
        last = max(1, n - 1)
        self.plot.setXRange(0, last, padding=0.02)
        if n and np.isfinite(y).any():
            hi = float(np.nanmax(y))
            self.plot.setYRange(0, hi * 1.1 if hi > 0 else 1, padding=0)
            top = hi * 1.1 if hi > 0 else 1
            pi.getAxis("left").setTicks([[(0, "0"), (top / 2, f"{top / 2:.2g}"), (top, f"{top:.2g}")]])
        else:
            self.plot.setYRange(0, 1, padding=0)
            pi.getAxis("left").setTicks([[(0, "0"), (1, "1")]])
        pi.getAxis("bottom").setTicks([[(0, "0"), (last, str(n - 1 if n else 0))]])
        self.sigma_curve.setVisible(self.details and n > 0)
        if self.details and n:
            sg = np.array([s.sigma for s in stats], dtype=float)
            # drawn on the same axis, rescaled to the diversity range so that its shape stays readable
            m = float(np.nanmax(sg)) or 1.0
            top = float(np.nanmax(y)) * 1.1 if np.isfinite(y).any() and float(np.nanmax(y)) > 0 else 1.0
            self.sigma_curve.setData(x, sg / m * top)


class CompareChart(_ChartBase):
    """Runs page: best score over time for the ticked runs, in SERIES colours."""

    def __init__(self) -> None:
        super().__init__()
        pi = self.plot.getPlotItem()
        for y, a in ((-200, 0.04), (0, 0.08), (200, 0.04)):
            _hline(pi, y, a)
        s = pg.InfiniteLine(pos=SOLVED, angle=0, pen=_dash(theme.GOOD, 1, 0.5))
        pi.addItem(s, ignoreBounds=True)
        pi.getAxis("left").setTicks([[(-200, "−200"), (0, "0"), (200, "200")]])
        self._curves: list = []
        self.empty.setText("Tick a run to compare")
        self.set_curves([])

    def set_curves(self, items: list[tuple[str, str, np.ndarray]]) -> None:
        pi = self.plot.getPlotItem()
        for c in self._curves:
            pi.removeItem(c)
        self._curves = []
        self._set_empty(not items)
        n = 1
        lo, hi = -300.0, 330.0
        for _name, color, y in items:
            c = pi.plot(np.arange(len(y)), y, pen=_pen(color, 1.75))
            self._curves.append(c)
            n = max(n, len(y))
            if len(y):
                lo, hi = min(lo, float(np.nanmin(y)) - 10), max(hi, float(np.nanmax(y)) + 10)
        self.plot.setXRange(0, max(1, n - 1), padding=0.02)
        self.plot.setYRange(lo, hi, padding=0)
        pi.getAxis("bottom").setTicks([[(0, "0"), (max(1, n - 1), str(n - 1 if items else 0))]])
