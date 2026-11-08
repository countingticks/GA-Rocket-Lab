"""Experiment window (UI_SPEC §8): Setup / Progress / Results with the same tokens, header and cards as the main window."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QScrollArea, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..config import (ACTIVATIONS, ALGORITHMS, CROSSOVER_METHODS, MUTATION_METHODS, SEED_POLICIES, SELECTION_METHODS,
                      SIGMA_SCHEDULES, Config, flatten)
from ..experiments import report
from ..experiments.runner import Experiment, ExperimentProgress, ExperimentRunner, Variant, load_experiment
from ..paths import PROJECT_ROOT, experiments_dir, presets_dir
from . import theme
from .widgets import Card, Combo, ElideLabel, HeaderBar, Pills, Spin, button, label

log = logging.getLogger(__name__)

ENUMS = {"algorithm": ALGORITHMS, "selection.method": SELECTION_METHODS, "crossover.method": CROSSOVER_METHODS,
         "mutation.method": MUTATION_METHODS, "mutation.schedule": SIGMA_SCHEDULES,
         "evaluation.seed_policy": SEED_POLICIES, "network.activation": ACTIVATIONS}
SKIP_SWEEP = {"version", "seed", "problem.name", "max_generations", "name", "target_fitness", "stagnation_generations"}
DEFAULT_SEC_PER_EPISODE = 0.007


def parse_overrides(text: str) -> dict:
    out = {}
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"'{part}' is not key=value")
        k, v = part.split("=", 1)
        v = v.strip()
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        out[k.strip()] = val
    return out


def format_overrides(o: dict) -> str:
    return "; ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in o.items())


def fmt_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {sec:02d} s"
    return f"{sec} s"


def _num(v: float, digits: int = 1) -> str:
    return "—" if v is None or v != v else f"{v:.{digits}f}".replace("-", "−")


class ExperimentThread(QThread):
    progress = Signal(object)
    message = Signal(str)
    finished_run = Signal(object, bool)  # output dir, cancelled
    failed = Signal(str)

    def __init__(self, exp: Experiment, workers: int):
        super().__init__()
        self.runner = ExperimentRunner(exp, workers, progress=self.progress.emit, log=self.message.emit)
        self.exp = exp

    def cancel(self) -> None:
        self.runner.cancel()

    def run(self) -> None:
        try:
            out = self.runner.run()
            self.message.emit("analysing results…")
            report.analyze(out)
            self.finished_run.emit(out, self.runner.cancelled)
        except Exception as exc:
            log.exception("experiment failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SweepDialog(QDialog):
    def __init__(self, parent: QWidget, base: Config):
        super().__init__(parent)
        self.setWindowTitle("Sweep")
        self.base = base
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.key = Combo()
        for k, v in flatten(base.to_dict()).items():
            if k in SKIP_SWEEP:
                continue
            if k in ENUMS or (isinstance(v, (int, float)) and not isinstance(v, bool)) or v is None:
                self.key.addItem(k)
        self.values = QLineEdit()
        self.values.setFixedHeight(34)
        self.values.setPlaceholderText("comma-separated, e.g. 0.05, 0.1, 0.2, 0.5")
        form.addRow("Parameter", self.key)
        form.addRow("Values", self.values)
        lay.addLayout(form)
        self.preview = label("", "caption", wrap=True)
        lay.addWidget(self.preview)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.values.textChanged.connect(self._update)
        self.key.currentTextChanged.connect(self._update)
        self.result_variants: list[Variant] = []

    def _parse(self) -> list[Variant]:
        k = self.key.currentText()
        vs = []
        for tok in self.values.text().split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = json.loads(tok)
            except json.JSONDecodeError:
                val = tok
            if k in ENUMS and val not in ENUMS[k]:
                raise ValueError(f"'{tok}' is not one of {', '.join(ENUMS[k])}")
            vs.append(Variant(f"{k.split('.')[-1]}={tok}", {k: val}))
        return vs

    def _update(self) -> None:
        try:
            vs = self._parse()
            theme.set_variant(self.preview, "role", "caption")
            self.preview.setText("Variants: " + ", ".join(v.name for v in vs) if vs else "")
        except ValueError as e:
            theme.set_variant(self.preview, "role", "error")
            self.preview.setText(str(e))

    def _accept(self) -> None:
        try:
            self.result_variants = self._parse()
        except ValueError:
            return
        if self.result_variants:
            self.accept()


class BoxPlot(QWidget):
    """Final scores per variant: boxes (radius 6, 14% fill, 2 px median), best variant in FLARE, dashed solve line."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(260)
        self.names: list[str] = []
        self.data: list[np.ndarray] = []
        self.threshold: float | None = None
        self.best = -1

    def set_data(self, names: list[str], data: list[np.ndarray], threshold: float | None, best: int) -> None:
        self.names, self.data, self.threshold, self.best = names, data, threshold, best
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.names:
            p.setPen(theme.qc(theme.INK_4))
            p.setFont(theme.sans(13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No results yet")
            return
        left, right, top, bottom = 44, 12, 12, 34
        w, h = self.width() - left - right, self.height() - top - bottom
        allv = np.concatenate([d for d in self.data if len(d)] or [np.array([0.0])])
        lo, hi = float(allv.min()), float(allv.max())
        if self.threshold is not None:
            lo, hi = min(lo, self.threshold), max(hi, self.threshold)
        span = max(1.0, hi - lo)
        lo, hi = lo - 0.08 * span, hi + 0.08 * span

        def Y(v: float) -> float:
            return top + (hi - v) / (hi - lo) * h

        p.setFont(theme.mono(11))
        step = _nice_step((hi - lo) / 4)
        v = np.ceil(lo / step) * step
        while v <= hi:
            p.setPen(theme.qc("#FFFFFF", 0.05))
            p.drawLine(int(left), int(Y(v)), int(left + w), int(Y(v)))
            p.setPen(theme.qc(theme.INK_4))
            p.drawText(QRectF(0, Y(v) - 8, left - 8, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{v:.0f}".replace("-", "−"))
            v += step
        if self.threshold is not None:
            pen = QPen(theme.qc(theme.GOOD, 0.5), 1, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([2, 5])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(int(left), int(Y(self.threshold)), int(left + w), int(Y(self.threshold)))
        n = len(self.names)
        slot = w / n
        bw = min(40.0, slot * 0.5)
        p.setFont(theme.sans(12))
        for i, (name, d) in enumerate(zip(self.names, self.data)):
            cx = left + slot * (i + 0.5)
            col = theme.FLARE if i == self.best else theme.INK_3
            if len(d):
                q1, med, q3 = np.percentile(d, [25, 50, 75])
                wl, wh = float(d.min()), float(d.max())
                p.setPen(QPen(theme.qc(col, 0.5), 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(int(cx), int(Y(wl)), int(cx), int(Y(wh)))
                p.setPen(QPen(theme.qc(col, 0.8), 1))
                p.setBrush(theme.qc(col, 0.14))
                p.drawRoundedRect(QRectF(cx - bw / 2, Y(q3), bw, max(2.0, Y(q1) - Y(q3))), 6, 6)
                p.setPen(QPen(theme.qc(col), 2))
                p.drawLine(int(cx - bw / 2), int(Y(med)), int(cx + bw / 2), int(Y(med)))
            p.setPen(theme.qc(theme.INK_2))
            fm = p.fontMetrics()
            text = fm.elidedText(name, Qt.TextElideMode.ElideRight, int(slot - 8))
            p.drawText(QRectF(cx - slot / 2, self.height() - bottom + 10, slot, 18), Qt.AlignmentFlag.AlignCenter, text)
        p.end()


def _nice_step(raw: float) -> float:
    raw = max(raw, 1e-9)
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def _table(cols: int, headers: list[str], right: tuple[int, ...] = ()) -> QTableWidget:
    t = QTableWidget(0, cols)
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide()
    t.verticalHeader().setDefaultSectionSize(48)
    t.horizontalHeader().setFixedHeight(40)
    t.horizontalHeader().setHighlightSections(False)
    t.setShowGrid(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    t.setTextElideMode(Qt.TextElideMode.ElideRight)
    t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    for c in range(cols):
        a = Qt.AlignmentFlag.AlignRight if c in right else Qt.AlignmentFlag.AlignLeft
        t.horizontalHeaderItem(c).setTextAlignment(a | Qt.AlignmentFlag.AlignVCenter)
    return t


def _fit_height(t: QTableWidget) -> None:
    t.setFixedHeight(40 + 48 * t.rowCount() + 4)


def _cell(text: str, color: str = theme.INK_2, mono: bool = False, right: bool = False, tip: str = "") -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setForeground(theme.qc(color))
    if mono:
        it.setFont(theme.mono(13))
    it.setTextAlignment((Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
    it.setToolTip(tip or text)
    return it


class _Dot(QWidget):
    def __init__(self, color: str) -> None:
        super().__init__()
        self.color = color
        self.setFixedSize(10, 10)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qc(self.color))
        p.drawEllipse(QRectF(0, 0, 10, 10))
        p.end()


class ExperimentWindow(QMainWindow):
    def __init__(self, get_panel_config: Callable[[], Config], settings: QSettings):
        super().__init__()
        self.setWindowTitle("GA Rocket Lab — Experiment")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 640)
        self.get_panel_config = get_panel_config
        self.settings = settings
        self.base: Config = Config()
        self.base_label_text = "Default configuration"
        self.thread: ExperimentThread | None = None
        self.current_out: Path | None = None
        self._t0 = 0.0
        self._run_wall: float | None = None
        self.analysis: report.Analysis | None = None
        self.groups: dict[str, str] = {}  # variant name -> group (from presets)
        self.question = ""

        central = QWidget()
        central.setObjectName("Root")
        central.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # no focus ring until the user tabs
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        left = QWidget()
        ll = QHBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(12)
        ll.addWidget(label("Experiment", "brand"))
        self.subtitle = label("", "sub")
        ll.addWidget(self.subtitle)
        self.pills = Pills(["Setup", "Progress", "Results"])
        right = QWidget()
        rl = QHBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        self.meta = label("", "sub")
        self.btn_copy = button("Copy table", "ghost", small=True, tip="Copy the summary as Markdown")
        rl.addWidget(self.meta)
        rl.addWidget(self.btn_copy)
        self.header = HeaderBar(left, self.pills, right)
        outer.addWidget(self.header)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_setup())
        self.stack.addWidget(self._build_progress())
        self.stack.addWidget(self._build_results())
        self.pills.selected.connect(self.stack.setCurrentIndex)
        self.btn_copy.clicked.connect(self._copy_md)
        self._refresh_base()
        self._update_estimate()
        self._update_header()

    # ---- compatibility helper
    def setCurrentIndex(self, i: int) -> None:  # noqa: N802
        self.stack.setCurrentIndex(i)
        self.pills.set_index(i)

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        QTimer.singleShot(0, self.centralWidget().setFocus)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self.header.layout_zones()

    def _update_header(self) -> None:
        self.subtitle.setText(self.question or self.name_edit.text().replace("_", " "))
        a = self.analysis
        if self.stack.currentIndex() == 2 and a is not None:
            n = sum(s.runs for s in a.summaries)
            if self._run_wall is not None:
                self.meta.setText(f"{n} runs · {fmt_duration(self._run_wall)}")
            else:
                total = sum(s.mean_time_s * s.runs for s in a.summaries if s.mean_time_s == s.mean_time_s)
                self.meta.setText(f"{n} runs · {fmt_duration(total)} of compute")
            self.btn_copy.show()
        else:
            try:
                exp = self.build_experiment()
                self.meta.setText(f"{exp.total_runs()} runs")
            except Exception:
                self.meta.setText("")
            self.btn_copy.hide()
        self.header.layout_zones()

    # ================================================================ setup page
    def _form_row(self, text: str, widget: QWidget) -> QWidget:
        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        lab = label(text, "label")
        lab.setFixedWidth(120)
        hl.addWidget(lab)
        hl.addWidget(widget, 1)
        return row

    def _build_setup(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        root = QHBoxLayout(page)
        root.setContentsMargins(20, 0, 20, 20)
        root.setSpacing(16)

        # variants card (flex)
        vc = Card()
        vl = QVBoxLayout(vc)
        vl.setContentsMargins(24, 22, 24, 20)
        vl.setSpacing(0)
        head = QHBoxLayout()
        head.addWidget(label("Variants", "title"))
        head.addSpacing(12)
        head.addWidget(label("Each variant changes the base settings", "sub"))
        head.addStretch()
        vl.addLayout(head)
        vl.addSpacing(8)
        self.table = _table(2, ["Name", "Overrides"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 220)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.doubleClicked.connect(lambda *_: self._edit_variant())
        vl.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(0, 12, 0, 0)
        for text, fn, var in (("Add current settings", self._add_current, ""), ("Sweep…", self._sweep, ""),
                              ("Edit", self._edit_variant, "ghost"), ("Duplicate", self._dup_variant, "ghost"),
                              ("Remove", self._remove_variant, "ghost")):
            b = button(text, var, small=True)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        vl.addLayout(row)
        root.addWidget(vc, 1)

        # settings card
        sc = Card()
        sc.setFixedWidth(400)
        sl = QVBoxLayout(sc)
        sl.setContentsMargins(24, 22, 24, 20)
        sl.setSpacing(10)
        sl.addWidget(label("Settings", "title"))
        self.name_edit = QLineEdit("my_experiment")
        self.name_edit.setFixedHeight(34)
        self.name_edit.textChanged.connect(lambda *_: self._update_header())
        sl.addWidget(self._form_row("Name", self.name_edit))
        brow = QHBoxLayout()
        brow.setSpacing(6)
        b1 = button("Use current settings", small=True)
        b1.clicked.connect(lambda: self.set_base(self.get_panel_config(), "Current panel configuration"))
        b2 = button("Load…", small=True)
        b2.clicked.connect(self._load_base)
        brow.addWidget(b1)
        brow.addWidget(b2)
        brow.addStretch()
        sl.addWidget(self._form_row("Base settings", self._wrap(brow)))
        self.base_summary = label("", "hint", wrap=True)
        sl.addWidget(self.base_summary)
        self.runs_spin = Spin()
        self.runs_spin.setRange(1, 200)
        self.runs_spin.setValue(30)
        self.mode_combo = Combo()
        self.mode_combo.addItem("Episodes", "episodes")
        self.mode_combo.addItem("Generations", "generations")
        self.budget_spin = Spin()
        self.budget_spin.setRange(1, 5_000_000)
        self.budget_spin.setSingleStep(500)
        self.workers_spin = Spin()
        self.workers_spin.setRange(1, 128)
        self.workers_spin.setValue(max(1, (os.cpu_count() or 2) - 1))
        sl.addWidget(self._form_row("Runs per variant", self.runs_spin))
        sl.addWidget(self._form_row("Budget in", self.mode_combo))
        self.budget_label = label("Budget", "label")
        brow2 = QWidget()
        bl = QHBoxLayout(brow2)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(10)
        self.budget_label.setFixedWidth(120)
        bl.addWidget(self.budget_label)
        bl.addWidget(self.budget_spin, 1)
        sl.addWidget(brow2)
        sl.addWidget(self._form_row("Workers", self.workers_spin))
        self.estimate = label("", "notice", wrap=True)
        sl.addSpacing(4)
        sl.addWidget(self.estimate)
        sl.addStretch()
        foot = QHBoxLayout()
        foot.setSpacing(6)
        b = button("Load preset…", "ghost", small=True)
        b.clicked.connect(self._load_preset)
        foot.addWidget(b)
        b = button("Save preset…", "ghost", small=True)
        b.clicked.connect(self._save_preset)
        foot.addWidget(b)
        foot.addStretch()
        self.run_btn = button("Run", "primary")
        self.run_btn.clicked.connect(self.start)
        foot.addWidget(self.run_btn)
        sl.addLayout(foot)
        root.addWidget(sc)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        for sp in (self.runs_spin, self.budget_spin, self.workers_spin):
            sp.valueChanged.connect(self._update_estimate)
        self._mode_changed()
        return page

    @staticmethod
    def _wrap(layout) -> QWidget:
        w = QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)
        return w

    def _mode_changed(self) -> None:
        gens = self.mode_combo.currentData() == "generations"
        self.budget_label.setText("Generations" if gens else "Episodes")
        if gens:
            self.budget_spin.setValue(self.base.max_generations)
        else:
            self.budget_spin.setValue(self.base.population_size * self.base.max_generations)
        self._update_estimate()

    def set_base(self, cfg: Config, label_text: str) -> None:
        self.base = cfg
        self.base_label_text = label_text
        self._refresh_base()
        self._mode_changed()

    def _load_base(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load base config", str(presets_dir()), "Config (*.json)")
        if path:
            try:
                self.set_base(Config.load(path), Path(path).name)
            except Exception as exc:
                QMessageBox.warning(self, "Config", str(exc))

    def _refresh_base(self) -> None:
        c = self.base
        self.base_summary.setText(
            f"{self.base_label_text}: {c.algorithm}, population {c.population_size}, {c.max_generations} generations, "
            f"{c.elitism} elites, {c.selection.method} selection, {c.crossover.method} crossover, "
            f"{c.mutation.method} mutation (σ {c.mutation.sigma:g}), network {list(c.network.hidden)} {c.network.activation}.")

    # ---- variants
    def variants(self) -> list[Variant]:
        out = []
        for r in range(self.table.rowCount()):
            name = self.table.item(r, 0).text()
            out.append(Variant(name, parse_overrides(self.table.item(r, 1).text()), self.groups.get(name, "")))
        return out

    def _set_variants(self, vs: list[Variant]) -> None:
        self.table.setRowCount(0)
        for v in vs:
            self._append(v)

    def _append(self, v: Variant) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, _cell(v.name, theme.INK))
        self.table.setItem(r, 1, _cell(format_overrides(v.overrides), theme.INK_3))
        if v.group:
            self.groups[v.name] = v.group
        self._update_estimate()

    def _add_current(self) -> None:
        cfg = self.get_panel_config()
        diff = {k: new for k, (old, new) in self.base.diff(cfg).items() if k not in ("max_generations",)}
        diff = {k: (list(v) if isinstance(v, tuple) else v) for k, v in diff.items()}
        name, ok = QInputDialog.getText(self, "Variant name", "Name:", text=format_overrides(diff)[:40] or "base")
        if ok and name.strip():
            self._append(Variant(name.strip(), diff))

    def _sweep(self) -> None:
        dlg = SweepDialog(self, self.base)
        if dlg.exec():
            for v in dlg.result_variants:
                self._append(v)

    def _edit_variant(self) -> None:
        r = self.table.currentRow()
        if r < 0:
            return
        text, ok = QInputDialog.getText(self, "Edit overrides", "key=value; key=value", text=self.table.item(r, 1).text())
        if not ok:
            return
        try:
            o = parse_overrides(text)
            self.base.with_overrides(o).validate()
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Overrides", str(exc))
            return
        self.table.item(r, 1).setText(format_overrides(o))

    def _remove_variant(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)
            self._update_estimate()

    def _dup_variant(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self._append(Variant(self.table.item(r, 0).text() + " (copy)", parse_overrides(self.table.item(r, 1).text())))

    # ---- presets
    def _load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load experiment preset", str(presets_dir()), "Experiment (*.json)")
        if not path:
            return
        try:
            exp = load_experiment(path)
            self.name_edit.setText(exp.name)
            self.question = exp.question
            self.base = exp.base()
            self.base_label_text = f"{exp.base_config if isinstance(exp.base_config, str) else 'inline config'}" + (
                " + overrides" if exp.base_overrides else "")
            self.groups = {}
            self._refresh_base()
            self.runs_spin.setValue(exp.runs)
            i = self.mode_combo.findData(exp.budget_mode)
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(max(0, i))
            self.mode_combo.blockSignals(False)
            self.budget_label.setText("Generations" if exp.budget_mode == "generations" else "Episodes")
            self.budget_spin.setValue(exp.budget)
            self._set_variants(exp.variants)
            self._update_header()
        except Exception as exc:
            QMessageBox.warning(self, "Preset", f"Could not load {path}: {exc}")

    def build_experiment(self) -> Experiment:
        return Experiment(self.name_edit.text().strip() or "experiment", self.base.to_dict(), self.runs_spin.value(),
                          self.mode_combo.currentData(), self.budget_spin.value(), self.variants(), question=self.question)

    def _save_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save experiment preset", str(presets_dir() / f"{self.name_edit.text()}.json"),
                                              "Experiment (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(self.build_experiment().to_dict(), indent=2), encoding="utf-8")
            except Exception as exc:
                QMessageBox.warning(self, "Preset", str(exc))

    def _update_estimate(self) -> None:
        try:
            exp = self.build_experiment()
            n = exp.total_runs()
            if not exp.variants:
                self.estimate.setText("Add at least one variant.")
                return
            cfg = exp.variant_config(exp.variants[0], 0)
            eps = cfg.max_generations * cfg.population_size * cfg.evaluation.episodes_per_eval
            spe = float(self.settings.value("sec_per_episode", DEFAULT_SEC_PER_EPISODE))
            minutes = n * (eps * spe + 3.0) / self.workers_spin.value() / 60.0
            self.estimate.setText(f"{n} runs · ~{eps} episodes each · est. {minutes:.0f} min")
        except Exception as exc:
            self.estimate.setText(f"({exc})")
        if hasattr(self, "header"):
            self._update_header()

    # ================================================================ progress page
    def _build_progress(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        root = QVBoxLayout(page)
        root.setContentsMargins(20, 0, 20, 20)
        root.setSpacing(16)
        top = Card()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(24, 22, 24, 22)
        tl.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label("Progress", "title"))
        head.addStretch()
        self.eta_label = label("Not running", "sub")
        head.addWidget(self.eta_label)
        tl.addLayout(head)
        self.total_bar = QProgressBar()
        self.total_bar.setTextVisible(False)
        tl.addWidget(self.total_bar)
        self.total_text = label("0 of 0 runs", "caption")
        tl.addWidget(self.total_text)
        self.variant_bars: dict[str, QProgressBar] = {}
        self.bars_layout = QVBoxLayout()
        self.bars_layout.setSpacing(8)
        tl.addSpacing(6)
        tl.addLayout(self.bars_layout)
        root.addWidget(top)
        lc = Card()
        ll = QVBoxLayout(lc)
        ll.setContentsMargins(24, 22, 24, 20)
        ll.addWidget(label("Log", "title"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        ll.addWidget(self.log_view, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.cancel_btn = button("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.cancel_btn)
        ll.addLayout(row)
        root.addWidget(lc, 1)
        return page

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def start(self) -> None:
        if self.is_running():
            return
        exp = self.build_experiment()
        errs = exp.validate()
        if errs:
            QMessageBox.warning(self, "Experiment", "\n".join(errs))
            return
        self.thread = ExperimentThread(exp, self.workers_spin.value())
        t = self.thread
        t.progress.connect(self._on_progress)
        t.message.connect(self.log_view.appendPlainText)
        t.finished_run.connect(self._on_finished)
        t.failed.connect(self._on_failed)
        self.total_bar.setRange(0, exp.total_runs())
        self.total_bar.setValue(0)
        theme.set_variant(self.total_bar, "done", "false")
        self.total_text.setText(f"0 of {exp.total_runs()} runs")
        for b in self.variant_bars.values():
            b.parentWidget().setParent(None)
        self.variant_bars.clear()
        for v in exp.variants:
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(12)
            lab = ElideLabel(v.name)
            lab.setProperty("role", "label")
            lab.setFixedWidth(180)
            b = QProgressBar()
            b.setRange(0, exp.runs)
            b.setTextVisible(False)
            hl.addWidget(lab)
            hl.addWidget(b, 1)
            cnt = label(f"0 / {exp.runs}", "mono")
            cnt.setFixedWidth(60)
            cnt.setAlignment(Qt.AlignmentFlag.AlignRight)
            b.counter = cnt  # type: ignore[attr-defined]
            hl.addWidget(cnt)
            self.bars_layout.addWidget(row)
            self.variant_bars[v.name] = b
        self.log_view.clear()
        self._t0 = time.time()
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.question = exp.question
        self.setCurrentIndex(1)
        self._update_header()
        t.start()

    def _on_progress(self, p: ExperimentProgress) -> None:
        self.total_bar.setValue(p.done)
        self.total_text.setText(f"{p.done} of {p.total} runs")
        for name, n in p.per_variant.items():
            b = self.variant_bars.get(name)
            if b is not None:
                b.setValue(n)
                b.counter.setText(f"{n} / {b.maximum()}")  # type: ignore[attr-defined]
                theme.set_variant(b, "done", "true" if n >= b.maximum() else "false")
        el = time.time() - self._t0
        eta = el / p.done * (p.total - p.done) if p.done else 0
        self.eta_label.setText(f"Elapsed {fmt_duration(el)} · about {fmt_duration(eta)} left")
        if p.done:
            self.settings.setValue("sec_per_episode_last", el)

    def cancel(self) -> None:
        if self.is_running():
            self.log_view.appendPlainText("Cancelling…")
            self.thread.cancel()
            self.cancel_btn.setEnabled(False)

    def _on_failed(self, msg: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        QMessageBox.warning(self, "Experiment failed", msg)

    def _on_finished(self, out: Path, cancelled: bool) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._run_wall = time.time() - self._t0
        self.eta_label.setText(("Cancelled — partial results are shown" if cancelled else "Finished") + f" in {fmt_duration(self._run_wall)}")
        try:
            from ..experiments.runner import load_results

            res = [r for rs in load_results(out).values() for r in rs]
            if res and not cancelled:
                spe = sum(r["time_s"] for r in res) / max(1, sum(r["episodes"] for r in res))
                self.settings.setValue("sec_per_episode", spe)
        except Exception:
            pass
        self.open_results(out, wall=self._run_wall)

    # ================================================================ results page
    def _build_results(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        page.setObjectName("Page")
        scroll.setWidget(page)
        root = QVBoxLayout(page)
        root.setContentsMargins(20, 0, 20, 20)
        root.setSpacing(16)
        self.partial_label = label("", "notice")
        root.addWidget(self.partial_label)

        tc = Card()
        tl = QVBoxLayout(tc)
        tl.setContentsMargins(12, 4, 12, 8)
        self.summary_table = _table(5, ["Variant", "Average ± sd", "Median", "Solved", "On pad"], right=(1, 2, 3, 4))
        self.summary_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3, 4):
            self.summary_table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        tl.addWidget(self.summary_table)
        root.addWidget(tc)

        row = QHBoxLayout()
        row.setSpacing(16)
        bc = Card()
        bl = QVBoxLayout(bc)
        bl.setContentsMargins(24, 20, 24, 16)
        bl.setSpacing(2)
        bl.addWidget(label("Final scores", "title"))
        self.box_caption = label("The dashed line is the solve threshold.", "sub")
        bl.addWidget(self.box_caption)
        bl.addSpacing(8)
        self.box_widget = BoxPlot()
        bl.addWidget(self.box_widget, 1)
        row.addWidget(bc, 1)
        rc = Card()
        rl = QVBoxLayout(rc)
        rl.setContentsMargins(12, 20, 12, 8)
        rl.setSpacing(2)
        t = label("Is the difference real?", "title")
        t.setContentsMargins(12, 0, 12, 0)
        rl.addWidget(t)
        self.kw_label = label("", "sub", wrap=True)
        self.kw_label.setContentsMargins(12, 0, 12, 0)
        rl.addWidget(self.kw_label)
        rl.addSpacing(4)
        self.test_table = _table(3, ["Comparison", "p", "Verdict"], right=(1,))
        self.test_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.test_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.test_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        rl.addWidget(self.test_table)
        rl.addStretch()
        row.addWidget(rc, 1)
        root.addLayout(row, 1)

        brow = QHBoxLayout()
        self.btn_details = button("Details", "ghost", small=True, tip="Min / Max, Cliff's δ and the convergence chart")
        self.btn_details.setCheckable(True)
        self.btn_details.toggled.connect(self._toggle_details)
        brow.addWidget(self.btn_details)
        b = button("Open output folder", "ghost", small=True)
        b.clicked.connect(self._open_folder)
        brow.addWidget(b)
        brow.addStretch()
        root.addLayout(brow)

        self.details_box = QWidget()
        dl = QVBoxLayout(self.details_box)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(16)
        c1 = Card()
        l1 = QVBoxLayout(c1)
        l1.setContentsMargins(12, 16, 12, 8)
        t1 = label("All numbers", "title")
        t1.setContentsMargins(12, 0, 12, 4)
        l1.addWidget(t1)
        self.details_summary = _table(len(report.SUMMARY_HEADER), report.SUMMARY_HEADER, right=tuple(range(1, len(report.SUMMARY_HEADER))))
        self.details_summary.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        l1.addWidget(self.details_summary)
        dl.addWidget(c1)
        c2 = Card()
        l2 = QVBoxLayout(c2)
        l2.setContentsMargins(12, 16, 12, 8)
        t2 = label("Pairwise tests", "title")
        t2.setContentsMargins(12, 0, 12, 4)
        l2.addWidget(t2)
        self.details_tests = _table(len(report.TEST_HEADER), report.TEST_HEADER, right=(2, 3, 4))
        self.details_tests.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.details_tests.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        l2.addWidget(self.details_tests)
        dl.addWidget(c2)
        c3 = Card()
        l3 = QVBoxLayout(c3)
        l3.setContentsMargins(24, 20, 24, 20)
        l3.addWidget(label("Convergence", "title"))
        self.conv_label = QLabel()
        self.conv_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.conv_label.setMinimumHeight(260)
        l3.addWidget(self.conv_label)
        dl.addWidget(c3)
        self.details_box.hide()
        root.addWidget(self.details_box)
        self._pix: dict[str, QPixmap] = {}
        return scroll

    def _toggle_details(self, on: bool) -> None:
        self.details_box.setVisible(on)
        self._rescale()

    def open_results(self, out: Path, wall: float | None = None) -> None:
        out = Path(out)
        try:
            report.analyze(out)
            a = report.analysis_of(out)
        except Exception as exc:
            QMessageBox.warning(self, "Results", f"Could not analyse {out}: {exc}")
            return
        self.current_out = out
        self.analysis = a
        self._run_wall = wall
        try:
            exp = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
            self.question = str(exp.get("question", ""))
        except Exception:
            pass
        self.partial_label.setText("Partial results — not all planned runs finished." if a.partial else "")
        self.partial_label.setVisible(a.partial)
        sums = [s for s in a.summaries if s.runs]
        medians = [s.median for s in sums]
        best = int(np.nanargmax(medians)) if medians and not all(m != m for m in medians) else -1
        best_name = sums[best].name if best >= 0 else None
        self.summary_table.setRowCount(len(sums))
        for r, s in enumerate(sums):
            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(14, 0, 0, 0)
            hl.setSpacing(10)
            hl.addWidget(_Dot(theme.FLARE if s.name == best_name else theme.INK_4))
            nm = ElideLabel(s.name)
            nm.setProperty("role", "body")
            hl.addWidget(nm, 1)
            self.summary_table.setCellWidget(r, 0, w)
            self.summary_table.setItem(r, 0, _cell("", tip=s.name))
            self.summary_table.setItem(r, 1, _cell(f"{_num(s.mean)} ± {_num(s.std)}", theme.INK_2, True, True))
            self.summary_table.setItem(r, 2, _cell(_num(s.median), theme.INK_2, True, True))
            solved = "—" if s.success_rate is None else f"{round(s.success_rate * s.runs)} of {s.runs}"
            self.summary_table.setItem(r, 3, _cell(solved, theme.INK_2, True, True))
            on_pad = "—" if s.on_pad_rate is None else f"{round(100 * s.on_pad_rate)}%"
            self.summary_table.setItem(r, 4, _cell(on_pad, theme.INK_2, True, True))
        _fit_height(self.summary_table)
        # box plot
        names = [s.name for s in sums]
        self.box_widget.set_data(names, [a.scores.get(n, np.array([])) for n in names], a.threshold, best)
        per = max((s.runs for s in sums), default=0)
        self.box_caption.setText(f"{per} runs per variant. The dashed line is the solve threshold.")
        # tests
        kw = "   ".join(f"Kruskal–Wallis{' (' + g + ')' if g else ''} p {'< 0.001' if p < 0.001 else '= ' + format(p, '.3f')}."
                        for g, _h, p in a.kruskal)
        self.kw_label.setText("Mann–Whitney U with Holm correction. " + kw)
        self.test_table.setRowCount(len(a.tests))
        for r, t in enumerate(a.tests):
            real = t.p_holm < 0.05
            verdict = t.verdict.split(" (")[0] if real else "No real difference"
            p_txt = "<0.001" if t.p_holm < 0.001 else f"{t.p_holm:.3f}"
            self.test_table.setItem(r, 0, _cell(f"{t.a} vs {t.b}", theme.INK))
            self.test_table.setItem(r, 1, _cell(p_txt, theme.GOOD if real else theme.INK_3, True, True))
            self.test_table.setItem(r, 2, _cell(verdict, theme.GOOD if real else theme.INK_3))
        _fit_height(self.test_table)
        # details
        rows = report.summary_rows(a)
        self.details_summary.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.details_summary.setItem(r, c, _cell(text, theme.INK if c == 0 else theme.INK_2, c > 0, c > 0))
        _fit_height(self.details_summary)
        trows = report.test_rows(a)
        self.details_tests.setRowCount(len(trows))
        for r, (row, t) in enumerate(zip(trows, a.tests)):
            for c, text in enumerate(row):
                self.details_tests.setItem(r, c, _cell(text, theme.GOOD if (c == 3 and t.p_holm < 0.05) else theme.INK_2, c in (2, 3, 4), c in (2, 3, 4)))
        _fit_height(self.details_tests)
        self._pix = {"box": QPixmap(str(out / "boxplot.png")), "conv": QPixmap(str(out / "convergence.png"))}
        self.setCurrentIndex(2)
        self._update_header()
        QTimer.singleShot(0, self._rescale)

    def _rescale(self) -> None:
        pm = self._pix.get("conv")
        if pm is not None and not pm.isNull():
            w = max(200, self.conv_label.width() - 8)
            self.conv_label.setPixmap(pm.scaledToWidth(min(w, pm.width()), Qt.TransformationMode.SmoothTransformation))

    def open_past(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open experiment folder", str(experiments_dir() if experiments_dir().exists() else PROJECT_ROOT))
        if d:
            if not (Path(d) / "experiment.json").exists():
                QMessageBox.warning(self, "Experiment", "That folder has no experiment.json.")
                return
            self.open_results(Path(d))

    def _open_folder(self) -> None:
        if self.current_out:
            os.startfile(str(self.current_out))  # noqa: S606

    def _copy_md(self) -> None:
        if self.analysis:
            QGuiApplication.clipboard().setText(report.markdown(self.analysis))

    def closeEvent(self, e) -> None:  # noqa: N802
        if self.is_running():
            if QMessageBox.question(self, "Experiment", "Cancel the experiment?") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.cancel()
            self.thread.wait(15000)
        e.accept()
