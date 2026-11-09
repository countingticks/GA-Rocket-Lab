"""Score card (UI_SPEC §5.2): hero best score, reliability line, progress track and six stats."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QPainter
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from ..config import Config
from ..criteria import needs_pad
from ..ga.history import GenerationStats
from . import theme
from .widgets import Card, label

SOLVED = 200.0
LO, HI = -300.0, 300.0


def fmt(v: float | None, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{digits}f}".replace("-", "−")


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


class Track(QWidget):
    """6 px bar from −300 to +300 with a tick at 200 and the label `200 = solved` under it."""

    def __init__(self) -> None:
        super().__init__()
        self.value: float | None = None
        self.good = False
        self.setFixedHeight(54)

    def set_value(self, v: float | None, good: bool) -> None:
        self.value, self.good = v, good
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        y = 20.0
        bar = QRectF(0, y, w, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qc(theme.FIELD))
        p.drawRoundedRect(bar, 3, 3)
        if self.value is not None and not math.isnan(self.value):
            frac = (max(LO, min(HI, self.value)) - LO) / (HI - LO)
            fw = max(6.0, w * frac)
            p.setBrush(theme.qc(theme.GOOD if self.good else theme.INK_2))
            p.drawRoundedRect(QRectF(0, y, fw, 6), 3, 3)
        tx = w * (SOLVED - LO) / (HI - LO)
        p.setBrush(theme.qc(theme.INK_3))
        p.drawRoundedRect(QRectF(tx - 1, y - 5, 2, 16), 1, 1)
        p.setFont(theme.mono(12))
        p.setPen(theme.qc(theme.INK_4))
        text = "200 = solved"
        tw = p.fontMetrics().horizontalAdvance(text)
        x = min(max(0.0, tx - tw / 2), w - tw)
        p.drawText(QRectF(x, y + 16, tw + 4, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        p.end()


STAT_TIPS = {
    "This generation": "Score of the best rocket of the current generation (average over its terrains).",
    "Average": "Average score of the whole population in this generation.",
    "Validation": "Score of the best rocket on fresh terrains it never trained on (checked every few generations).",
    "Generation": "Current generation out of the planned number.",
    "Episodes": "Landing attempts simulated so far (each rocket's flight counts once).",
    "Elapsed": "Training time, not counting pauses.",
}


class ScoreCard(Card):
    def __init__(self) -> None:
        super().__init__()
        self.pad_min: float | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 22)
        lay.setSpacing(0)
        self.k = label("Best score", "sub")
        lay.addWidget(self.k)
        self.hero = QLabel("—")
        self.hero.setProperty("tone", "dim")
        hf = theme.sans(52, 500)
        hf.setFeature(QFont.Tag("tnum"), 1)  # tabular figures keep the digits from jumping as the score changes
        self.hero.setFont(hf)
        self.hero.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.hero)
        self.sub = QLabel("Press Start to train")
        self.sub.setTextFormat(Qt.TextFormat.RichText)
        self.sub.setProperty("role", "sub")
        lay.addSpacing(4)
        lay.addWidget(self.sub)
        lay.addSpacing(16)
        self.track = Track()
        lay.addWidget(self.track)
        self.stats_box = QWidget()
        grid = QGridLayout(self.stats_box)
        grid.setContentsMargins(0, 8, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(14)
        self.values: dict[str, QLabel] = {}
        for i, name in enumerate(STAT_TIPS):
            k = label(name, "k")
            v = label("—", "stat")
            v.setTextFormat(Qt.TextFormat.RichText)
            if name in ("This generation", "Generation"):
                v.setProperty("hi", "true")
            tip = STAT_TIPS[name]
            k.setToolTip(tip)
            v.setToolTip(tip)
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(k)
            col.addWidget(v)
            grid.addLayout(col, i // 3, i % 3)
            self.values[name] = v
        for c in range(3):
            grid.setColumnStretch(c, 1)
        lay.addWidget(self.stats_box)

    def set_compact(self, compact: bool) -> None:
        self.stats_box.setVisible(not compact)

    def reset(self, text: str = "Press Start to train") -> None:
        self.k.setText("Best score")
        self.hero.setText("—")
        theme.set_variant(self.hero, "tone", "dim")
        self.sub.setText(text)
        self.track.set_value(None, False)
        for v in self.values.values():
            v.setText("—")

    def _stat(self, name: str, text: str) -> None:
        self.values[name].setText(text)

    def set_criterion(self, cfg: Config) -> None:
        """The pad rule of the run being shown (None when landing anywhere counts)."""
        self.pad_min = cfg.evaluation.min_on_pad_rate if needs_pad(cfg) else None

    def show_stats(self, s: GenerationStats, last_val: float, max_gen: int, last_pad: float = math.nan) -> None:
        self.k.setText("Best score")
        score_ok = not math.isnan(last_val) and last_val >= SOLVED
        pad_known = not math.isnan(last_pad)
        pad_ok = self.pad_min is None or (pad_known and last_pad + 1e-9 >= self.pad_min)
        reliable = score_ok and pad_ok
        self.hero.setText(fmt(s.best_ever))
        theme.set_variant(self.hero, "tone", "")
        if reliable:
            self.sub.setText(f'<span style="color:{theme.GOOD}">Landed reliably</span> · validated {fmt(last_val)}'
                             + ("" if self.pad_min is None else f" · {round(100 * last_pad)}% on pad"))
        elif score_ok and pad_known:
            self.sub.setText(f"Score passes, but only {round(100 * last_pad)}% land on the pad")
        else:
            self.sub.setText("Not landing reliably yet")
        self.track.set_value(s.best_ever, reliable)
        self._stat("This generation", fmt(s.best))
        self._stat("Average", fmt(s.mean))
        self._stat("Validation", fmt(last_val) + (f" · {round(100 * last_pad)}% pad" if pad_known and not math.isnan(last_val) else ""))
        self._stat("Generation", f'{s.gen + 1}<span style="color:{theme.INK_4}"> / {max_gen}</span>')
        self._stat("Episodes", fmt_int(s.evals_total))
        self._stat("Elapsed", fmt_time(s.wall_time_s))

    def show_individual(self, s: GenerationStats, max_gen: int, last_val: float, last_pad: float = math.nan) -> None:
        """Replay: the numbers of the replayed generation's best individual."""
        self.show_stats(s, last_val, max_gen, last_pad)
        self.k.setText(f"Best of generation {s.gen}")
        self.hero.setText(fmt(s.best))
        self.sub.setText(f"Average of that generation {fmt(s.mean)}")
        self.track.set_value(s.best, s.best >= SOLVED)
