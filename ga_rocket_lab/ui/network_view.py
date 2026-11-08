"""Network view: the MLP of one individual with live activations (UI_SPEC §5.3)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..nn.mlp import MLP
from . import theme

INPUT_LABELS = ["x", "y", "vx", "vy", "angle", "spin", "leg L", "leg R"]
OUTPUT_LABELS = ["idle", "left", "main", "right"]


def _mix(base: QColor, top: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(int(base.red() + (top.red() - base.red()) * t), int(base.green() + (top.green() - base.green()) * t),
                  int(base.blue() + (top.blue() - base.blue()) * t))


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
        self._radius = 6.0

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
        left, right, top, bottom = 70, 70, 12, 12
        n_layers = len(sizes)
        self._pos = []
        max_n = max(sizes)
        spacing = min((h - top - bottom) / max(1, max_n), 34.0)
        self._radius = max(2.0, min(6.0, spacing * 0.36))
        for i, n in enumerate(sizes):
            x = left + i * (w - left - right) / max(1, n_layers - 1)
            col_h = (n - 1) * spacing
            y0 = (h - col_h) / 2
            self._pos.append([QPointF(x, y0 + j * spacing) for j in range(n)])

    def _render_edges(self) -> None:
        assert self.mlp is not None and self.genome is not None
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pm.setDevicePixelRatio(dpr)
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
                    op = a * a  # opacity grows with |w|^2
                    if op < 0.05:
                        continue
                    col = theme.qc(theme.FLARE if v > 0 else theme.INK_2, min(1.0, op * 0.95))
                    p.setPen(QPen(col, 0.5 + 1.2 * a))
                    p.drawLine(self._pos[li][i], self._pos[li + 1][j])
        p.end()
        self._edges = pm

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.mlp is None or self.genome is None:
            p.setFont(theme.sans(13))
            p.setPen(theme.qc(theme.INK_4))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No network to show yet")
            return
        self._layout()
        if self._edges is None or self._edges.deviceIndependentSize().toSize() != self.size():
            self._render_edges()
        p.drawPixmap(0, 0, self._edges)
        r = self._radius
        base, neg, pos = QColor(theme.SURFACE_2), QColor(theme.INK_2), QColor(theme.FLARE)
        last = len(self._pos) - 1
        for li, col in enumerate(self._pos):
            acts = self.acts[li] if self.acts is not None and li < len(self.acts) else None
            if acts is not None and li == last:
                acts = acts / (float(np.abs(acts).max()) or 1.0)
            for j, pt in enumerate(col):
                fill = base
                if acts is not None:
                    a = float(np.clip(acts[j] / max(1.0, abs(acts[j])), -1, 1)) if li < last else float(acts[j])
                    fill = _mix(base, pos, a) if a >= 0 else _mix(base, neg, -a * 0.7)
                chosen = li == last and self.chosen is not None and j == self.chosen
                p.setPen(QPen(theme.qc(theme.INK) if chosen else theme.qc(theme.INK, 0.2), 2 if chosen else 1))
                p.setBrush(fill)
                p.drawEllipse(pt, r, r)
        p.setFont(theme.mono(11))
        if len(self._pos[0]) == len(INPUT_LABELS):
            p.setPen(theme.qc(theme.INK_3))
            for pt, lab in zip(self._pos[0], INPUT_LABELS):
                p.drawText(QRectF(pt.x() - 66, pt.y() - 8, 54, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lab)
        if len(self._pos[-1]) == len(OUTPUT_LABELS):
            for j, (pt, lab) in enumerate(zip(self._pos[-1], OUTPUT_LABELS)):
                p.setPen(theme.qc(theme.INK if j == self.chosen else theme.INK_3))
                p.drawText(QRectF(pt.x() + 14, pt.y() - 8, 56, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, lab)


class NetworkView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = _Canvas()
        lay.addWidget(self.canvas, 1)
        self.mlp: MLP | None = None
        self.genome: np.ndarray | None = None
        self.caption = ""

    def set_network(self, hidden: tuple[int, ...], activation: str, genome: np.ndarray | None, title: str = "") -> None:
        if genome is None:
            self.mlp, self.genome = None, None
            self.canvas.set_network(None, None)
            self.caption = ""
            return
        mlp = MLP([8, *hidden, 4], activation)
        self.mlp, self.genome = mlp, genome
        self.canvas.set_network(mlp, genome)
        arch = " → ".join(str(n) for n in hidden)
        self.caption = f"8 inputs → {arch} → 4 actions · {mlp.n_genes} weights found by the GA"

    def update_obs(self, obs: np.ndarray | None, show_activations: bool) -> None:
        if self.mlp is None or self.genome is None or obs is None or not show_activations:
            self.canvas.set_activations(None, None)
            return
        out, acts = self.mlp.forward(self.genome[None, :], obs[None, :], return_activations=True)
        self.canvas.set_activations([a[0] for a in acts], int(np.argmax(out[0])))
