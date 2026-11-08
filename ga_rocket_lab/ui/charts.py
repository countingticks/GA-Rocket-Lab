"""pyqtgraph charts: Fitness (with config-change markers and run overlays) and Diversity (SPEC 6.9)."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QToolTip, QVBoxLayout, QWidget

from ..ga.history import ConfigChange, GenerationStats
from . import theme

pg.setConfigOptions(antialias=True, background=theme.PANEL, foreground=theme.MUTED)


def _pen(color: str, width: float = 1.0, style=Qt.PenStyle.SolidLine) -> QPen:
    p = pg.mkPen(color=color, width=width)
    p.setStyle(style)
    return p


def _style_plot(pw: pg.PlotWidget, xlabel: str = "Generation", ylabel: str = "") -> None:
    pw.setBackground(theme.PANEL)
    pi = pw.getPlotItem()
    pi.showGrid(x=True, y=True, alpha=0.15)
    for ax in ("left", "bottom"):
        a = pi.getAxis(ax)
        a.setPen(_pen(theme.BORDER))
        a.setTextPen(_pen(theme.MUTED))
    pi.setLabel("bottom", xlabel, color=theme.MUTED)
    if ylabel:
        pi.setLabel("left", ylabel, color=theme.MUTED)


class FitnessChart(QWidget):
    def __init__(self, solved_line: float | None = 200.0) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        lay.addWidget(self.plot)
        _style_plot(self.plot, "Generation", "Fitness")
        pi = self.plot.getPlotItem()
        self.legend = pi.addLegend(offset=(10, 5), labelTextColor=theme.TEXT, colCount=2)
        self.c_worst = pi.plot(name="worst", pen=_pen(theme.MUTED, 1))
        self.c_mean = pi.plot(name="mean", pen=_pen(theme.ELITE, 2))
        self.c_best = pi.plot(name="best", pen=_pen(theme.ACCENT, 2))
        self.c_ever = pi.plot(name="best ever", pen=_pen(theme.WARN, 1.5, Qt.PenStyle.DotLine))
        self.c_val = pi.plot(name="validation", pen=_pen(theme.OK, 1), symbol="o", symbolSize=6,
                             symbolBrush=theme.OK, symbolPen=None)
        self.solved = None
        if solved_line is not None:
            self.solved = pg.InfiniteLine(pos=solved_line, angle=0, pen=_pen(theme.OK, 1, Qt.PenStyle.DotLine),
                                          label="solved", labelOpts={"color": theme.OK, "position": 0.97})
            pi.addItem(self.solved)
        self._markers: list[pg.InfiniteLine] = []
        self._overlays: list[pg.PlotDataItem] = []
        self._stats: list[GenerationStats] = []
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.setMenuEnabled(True)  # right click -> pyqtgraph menu with Export

    def clear(self) -> None:
        self._stats = []
        self.set_stats([])
        self.set_changes([])

    def set_stats(self, stats: list[GenerationStats]) -> None:
        self._stats = stats
        x = np.array([s.gen for s in stats], dtype=float)
        for curve, attr in ((self.c_worst, "worst"), (self.c_mean, "mean"), (self.c_best, "best"), (self.c_ever, "best_ever")):
            curve.setData(x, np.array([getattr(s, attr) for s in stats], dtype=float))
        v = np.array([s.val_score for s in stats], dtype=float)
        ok = ~np.isnan(v)
        self.c_val.setData(x[ok], v[ok])
        if not stats:
            self.plot.setXRange(0, 50)
            self.plot.setYRange(-400, 300)
        else:
            self.plot.getPlotItem().enableAutoRange()

    def append(self, stats: list[GenerationStats]) -> None:
        self.set_stats(stats)

    def set_changes(self, changes: list[ConfigChange]) -> None:
        pi = self.plot.getPlotItem()
        for m in self._markers:
            pi.removeItem(m)
        self._markers = []
        for i, ch in enumerate(changes):
            line = pg.InfiniteLine(pos=ch.gen, angle=90, pen=_pen(theme.WARN, 1, Qt.PenStyle.DotLine),
                                   label=ch.label(), labelOpts={"color": theme.WARN, "position": 0.9 - 0.12 * (i % 3),
                                                                "rotateAxis": (1, 0), "anchors": [(1, 0), (1, 0)]})
            pi.addItem(line)
            self._markers.append(line)

    def set_overlays(self, items: list[tuple[str, str, np.ndarray]]) -> None:
        """Best-ever curves of other runs: [(name, colour, best_ever_array)]."""
        pi = self.plot.getPlotItem()
        for o in self._overlays:
            pi.removeItem(o)
            self.legend.removeItem(o)
        self._overlays = []
        for name, color, y in items:
            it = pi.plot(np.arange(len(y)), y, name=name, pen=_pen(color, 1.5, Qt.PenStyle.DotLine))
            self._overlays.append(it)

    def _hover(self, pos) -> None:
        if not self._stats:
            return
        vb = self.plot.getPlotItem().vb
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        x = vb.mapSceneToView(pos).x()
        i = int(round(x))
        if 0 <= i < len(self._stats):
            s = self._stats[i]
            val = "" if math.isnan(s.val_score) else f"\nvalidation {s.val_score:.1f}"
            QToolTip.showText(self.plot.mapToGlobal(self.plot.mapFromScene(pos)),
                              f"gen {s.gen}\nbest {s.best:.1f}\nmean {s.mean:.1f}\nworst {s.worst:.1f}\n"
                              f"best ever {s.best_ever:.1f}{val}", self.plot)


class DiversityChart(QWidget):
    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.addItem("Gene std", "std")
        self.combo.addItem("Pairwise distance", "dist")
        self.combo.setToolTip("How spread out the population is in gene space.")
        self.show_sigma = QCheckBox("Show σ")
        self.show_sigma.setToolTip("Overlay the current mutation σ on a secondary axis.")
        top.addWidget(self.combo)
        top.addWidget(self.show_sigma)
        top.addStretch()
        lay.addLayout(top)
        self.plot = pg.PlotWidget()
        lay.addWidget(self.plot)
        _style_plot(self.plot, "Generation", "Diversity")
        pi = self.plot.getPlotItem()
        self.curve = pi.plot(pen=_pen(theme.ELITE, 2))
        self.vb2 = pg.ViewBox()
        pi.showAxis("right")
        pi.scene().addItem(self.vb2)
        pi.getAxis("right").linkToView(self.vb2)
        self.vb2.setXLink(pi)
        pi.getAxis("right").setPen(_pen(theme.BORDER))
        pi.getAxis("right").setTextPen(_pen(theme.WARN))
        pi.getAxis("right").setLabel("σ", color=theme.WARN)
        self.sigma_curve = pg.PlotCurveItem(pen=_pen(theme.WARN, 1.5, Qt.PenStyle.DashLine))
        self.vb2.addItem(self.sigma_curve)
        pi.vb.sigResized.connect(self._sync)
        self.combo.currentIndexChanged.connect(lambda *_: self.refresh())
        self.show_sigma.toggled.connect(lambda *_: self.refresh())
        self._stats: list[GenerationStats] = []
        self._sync()
        self.refresh()

    def _sync(self) -> None:
        self.vb2.setGeometry(self.plot.getPlotItem().vb.sceneBoundingRect())
        self.vb2.linkedViewChanged(self.plot.getPlotItem().vb, self.vb2.XAxis)

    def set_stats(self, stats: list[GenerationStats]) -> None:
        self._stats = stats
        self.refresh()

    def refresh(self) -> None:
        stats = self._stats
        x = np.array([s.gen for s in stats], dtype=float)
        attr = "diversity_std" if self.combo.currentData() == "std" else "diversity_dist"
        self.curve.setData(x, np.array([getattr(s, attr) for s in stats], dtype=float))
        pi = self.plot.getPlotItem()
        on = self.show_sigma.isChecked()
        pi.getAxis("right").setVisible(on)
        self.sigma_curve.setVisible(on)
        if on:
            self.sigma_curve.setData(x, np.array([s.sigma for s in stats], dtype=float))
            self.vb2.enableAutoRange(axis=pg.ViewBox.YAxis)
        self._sync()
