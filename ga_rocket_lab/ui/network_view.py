"""Network view: draws the MLP of one individual with live activations (SPEC 6.9)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..nn.mlp import MLP
from ..problems.lunar_lander import ACTION_LABELS, OBS_LABELS
from . import theme


def _lerp(c1: QColor, c2: QColor, t: float) -> QColor:
    return QColor(int(c1.red() + (c2.red() - c1.red()) * t), int(c1.green() + (c2.green() - c1.green()) * t),
                  int(c1.blue() + (c2.blue() - c1.blue()) * t))


class _Canvas(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(120)
        self.mlp: MLP | None = None
        self.genome: np.ndarray | None = None
        self.acts: list[np.ndarray] | None = None
        self.chosen: int | None = None
        self._edges: QPixmap | None = None
        self._pos: list[list[QPointF]] = []
        self._radius = 7.0

    def set_network(self, mlp: MLP | None, genome: np.ndarray | None) -> None:
        self.mlp, self.genome = mlp, genome
        self.acts, self.chosen = None, None
        self._edges = None
        self.update()

    def set_activations(self, acts: list[np.ndarray] | None, chosen: int | None) -> None:
        self.acts, self.chosen = acts, chosen
        self.update()

    def resizeEvent(self, e) -> None:  # noqa: N802
        self._edges = None

    def _layout(self) -> None:
        assert self.mlp is not None
        sizes = self.mlp.layers
        w, h = self.width(), self.height()
        left, right, top, bottom = 70, 70, 14, 14
        L = len(sizes)
        self._pos = []
        max_n = max(sizes)
        spacing = (h - top - bottom) / max(1, max_n)
        self._radius = max(2.0, min(7.0, spacing * 0.45))
        for i, n in enumerate(sizes):
            x = left + i * (w - left - right) / max(1, L - 1)
            col_h = (n - 1) * spacing
            y0 = (h - col_h) / 2
            self._pos.append([QPointF(x, y0 + j * spacing) for j in range(n)])

    def _render_edges(self) -> None:
        assert self.mlp is not None and self.genome is not None
        pm = QPixmap(self.size())
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        layers = self.mlp.unpack(self.genome[None, :])
        wmax = max(float(np.abs(w).max()) for w, _ in layers) or 1.0
        for li, (w, _b) in enumerate(layers):
            w = w[0]
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    v = float(w[i, j])
                    a = abs(v) / wmax
                    if a < 0.04:
                        continue
                    col = theme.qc(theme.ACCENT if v > 0 else theme.ELITE, 0.12 + 0.75 * a)
                    p.setPen(QPen(col, 0.4 + 2.2 * a))
                    p.drawLine(self._pos[li][i], self._pos[li + 1][j])
        p.end()
        self._edges = pm

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.qc(theme.PANEL))
        if self.mlp is None or self.genome is None:
            p.setPen(theme.qc(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No network to show yet")
            return
        self._layout()
        if self._edges is None or self._edges.size() != self.size():
            self._render_edges()
        p.drawPixmap(0, 0, self._edges)
        r = self._radius
        base, neg, pos = QColor(theme.SURFACE), QColor(theme.ELITE), QColor(theme.ACCENT)
        for li, col in enumerate(self._pos):
            acts = self.acts[li] if self.acts is not None and li < len(self.acts) else None
            if acts is not None and li == len(self._pos) - 1:
                m = float(np.abs(acts).max()) or 1.0
                acts = acts / m
            for j, pt in enumerate(col):
                fill = base
                if acts is not None:
                    a = float(np.clip(acts[j] / max(1.0, abs(acts[j])), -1, 1)) if li < len(self._pos) - 1 else float(acts[j])
                    fill = _lerp(base, pos, a) if a >= 0 else _lerp(base, neg, -a)
                ring = theme.qc(theme.TEXT, 0.8)
                width = 1.0
                if li == len(self._pos) - 1 and self.chosen is not None and j == self.chosen:
                    ring, width = theme.qc(theme.OK), 2.5
                p.setPen(QPen(ring, width))
                p.setBrush(fill)
                p.drawEllipse(pt, r, r)
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(theme.qc(theme.MUTED))
        if len(self._pos[0]) == len(OBS_LABELS):
            for pt, lab in zip(self._pos[0], OBS_LABELS):
                p.drawText(QRectF(pt.x() - 66, pt.y() - 8, 54, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lab)
        if len(self._pos[-1]) == len(ACTION_LABELS):
            for pt, lab in zip(self._pos[-1], ACTION_LABELS):
                p.drawText(QRectF(pt.x() + 12, pt.y() - 8, 56, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lab)


class NetworkView(QWidget):
    choice_changed = None  # set by the main window: callable(index)

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.setToolTip("Which champion's network to show.")
        self.combo.hide()
        self.title = QLabel("")
        self.title.setStyleSheet(f"color: {theme.MUTED};")
        top.addWidget(self.combo)
        top.addWidget(self.title, 1)
        lay.addLayout(top)
        self.canvas = _Canvas()
        lay.addWidget(self.canvas, 1)
        self.caption = QLabel("")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(self.caption)
        self.mlp: MLP | None = None
        self.genome: np.ndarray | None = None

    def set_network(self, hidden: tuple[int, ...], activation: str, genome: np.ndarray | None, title: str = "") -> None:
        if genome is None:
            self.mlp, self.genome = None, None
            self.canvas.set_network(None, None)
            self.caption.setText("")
            self.title.setText(title)
            return
        mlp = MLP([8, *hidden, 4], activation)
        self.mlp, self.genome = mlp, genome
        self.canvas.set_network(mlp, genome)
        self.title.setText(title)
        self.caption.setText(f'{mlp.n_genes} parameters — this is the whole "AI"')

    def update_obs(self, obs: np.ndarray | None, show_activations: bool) -> None:
        if self.mlp is None or self.genome is None or obs is None or not show_activations:
            self.canvas.set_activations(None, None)
            return
        out, acts = self.mlp.forward(self.genome[None, :], obs[None, :], return_activations=True)
        self.canvas.set_activations([a[0] for a in acts], int(np.argmax(out[0])))
