"""Row of big numbers under the SimView (SPEC 6.10)."""

from __future__ import annotations

import math

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..ga.history import GenerationStats
from . import theme


class _Cell(QFrame):
    def __init__(self, title: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(0)
        self.title = QLabel(title)
        f = QFont(self.title.font())
        f.setPointSize(9)
        self.title.setFont(f)
        self.title.setStyleSheet(f"color: {theme.MUTED};")
        self.value = QLabel("–")
        vf = QFont(self.value.font())
        vf.setPointSize(14)
        vf.setBold(True)
        self.value.setFont(vf)
        lay.addWidget(self.title)
        lay.addWidget(self.value)

    def set(self, text: str, color: str | None = None, title: str | None = None) -> None:
        self.value.setText(text)
        self.value.setStyleSheet(f"color: {color or theme.TEXT};")
        if title is not None:
            self.title.setText(title)


def _num(v: float, solved: float | None = 200.0) -> tuple[str, str | None]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–", None
    return f"{v:,.1f}".replace(",", " "), (theme.OK if solved is not None and v >= solved else None)


class StatsBar(QWidget):
    TITLES = ["BEST", "MEAN", "BEST EVER", "VAL", "EVALS", "TIME", "σ"]

    def __init__(self) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.cells = [_Cell(t) for t in self.TITLES]
        for c in self.cells:
            c.setStyleSheet(f"_Cell {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER}; }}")
            lay.addWidget(c, 1)
        self.setFixedHeight(52)
        self.reset()

    def reset(self) -> None:
        self._restore_titles()
        for c in self.cells:
            c.set("–")

    def _restore_titles(self) -> None:
        for c, t in zip(self.cells, self.TITLES):
            c.title.setText(t)

    def show_stats(self, s: GenerationStats | None, last_val: float = math.nan, sigma: float | None = None) -> None:
        self._restore_titles()
        if s is None:
            self.reset()
            return
        for c, v in zip(self.cells[:3], (s.best, s.mean, s.best_ever)):
            c.set(*_num(v))
        self.cells[3].set(*_num(last_val))
        self.cells[4].set(f"{s.evals_total:,}".replace(",", " "))
        m, sec = divmod(int(s.wall_time_s), 60)
        self.cells[5].set(f"{m:02d}:{sec:02d}")
        sg = s.sigma if sigma is None else sigma
        self.cells[6].set("–" if math.isnan(sg) else f"{sg:.3g}")

    def show_champion_summary(self, cells: list[tuple[str, str, str | None]]) -> None:
        """Champion mode: up to 7 (title, value, colour) cells."""
        for i, c in enumerate(self.cells):
            if i < len(cells):
                t, v, col = cells[i]
                c.set(v, col, t)
                c.show()
            else:
                c.set("–", None, "")
