"""Experiment window: Setup / Progress / Results (SPEC 9)."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..config import (ACTIVATIONS, CROSSOVER_METHODS, MUTATION_METHODS, SEED_POLICIES, SELECTION_METHODS, SIGMA_SCHEDULES,
                      ALGORITHMS, Config, flatten)
from ..experiments import report
from ..experiments.runner import Experiment, ExperimentProgress, ExperimentRunner, Variant, load_experiment
from ..paths import PROJECT_ROOT, experiments_dir, presets_dir
from . import theme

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
        self.key = QComboBox()
        for k, v in flatten(base.to_dict()).items():
            if k in SKIP_SWEEP:
                continue
            if k in ENUMS or (isinstance(v, (int, float)) and not isinstance(v, bool)) or v is None:
                self.key.addItem(k)
        self.values = QLineEdit()
        self.values.setPlaceholderText("comma-separated, e.g. 0.05, 0.1, 0.2, 0.5")
        form.addRow("Parameter", self.key)
        form.addRow("Values", self.values)
        lay.addLayout(form)
        self.preview = QLabel("")
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet(f"color: {theme.MUTED};")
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
            self.preview.setStyleSheet(f"color: {theme.MUTED};")
            self.preview.setText("Variants: " + ", ".join(v.name for v in vs) if vs else "")
        except ValueError as e:
            self.preview.setStyleSheet(f"color: {theme.BAD};")
            self.preview.setText(str(e))

    def _accept(self) -> None:
        try:
            self.result_variants = self._parse()
        except ValueError:
            return
        if self.result_variants:
            self.accept()


class ExperimentWindow(QMainWindow):
    def __init__(self, get_panel_config: Callable[[], Config], settings: QSettings):
        super().__init__()
        self.setWindowTitle("GA Rocket Lab — Experiments")
        self.resize(1200, 800)
        self.get_panel_config = get_panel_config
        self.settings = settings
        self.base: Config = Config()
        self.base_label_text = "Default configuration"
        self.thread: ExperimentThread | None = None
        self.current_out: Path | None = None
        self._t0 = 0.0
        self.analysis: report.Analysis | None = None
        self.groups: dict[str, str] = {}  # variant name -> group (from presets)

        tabs = QTabWidget()
        self.tabs = tabs
        self.setCentralWidget(tabs)
        tabs.addTab(self._build_setup(), "Setup")
        tabs.addTab(self._build_progress(), "Progress")
        tabs.addTab(self._build_results(), "Results")
        self._refresh_base()
        self._update_estimate()

    # ================================================================ setup tab
    def _build_setup(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.name_edit = QLineEdit("my_experiment")
        form.addRow("Name", self.name_edit)
        row = QHBoxLayout()
        b1 = QPushButton("Use current panel config")
        b1.clicked.connect(lambda: self.set_base(self.get_panel_config(), "Current panel configuration"))
        b2 = QPushButton("Load config…")
        b2.clicked.connect(self._load_base)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch()
        form.addRow("Base config", row)
        lay.addLayout(form)
        self.base_summary = QPlainTextEdit()
        self.base_summary.setReadOnly(True)
        self.base_summary.setMaximumHeight(90)
        lay.addWidget(self.base_summary)

        lay.addWidget(QLabel("Variants (each one overrides the base config):"))
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Name", "Overrides"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.doubleClicked.connect(lambda *_: self._edit_variant())
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        for text, fn in (("Add current panel config as variant", self._add_current), ("Sweep…", self._sweep),
                         ("Edit", self._edit_variant), ("Remove", self._remove_variant), ("Duplicate", self._dup_variant)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)

        form2 = QFormLayout()
        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 200)
        self.runs_spin.setValue(30)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Episodes", "episodes")
        self.mode_combo.addItem("Generations", "generations")
        self.budget_spin = QSpinBox()
        self.budget_spin.setRange(1, 5_000_000)
        self.budget_spin.setSingleStep(500)
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 128)
        self.workers_spin.setValue(max(1, (os.cpu_count() or 2) - 1))
        form2.addRow("Runs per variant", self.runs_spin)
        form2.addRow("Budget mode", self.mode_combo)
        self.budget_label = QLabel("Budget")
        form2.addRow(self.budget_label, self.budget_spin)
        form2.addRow("Workers", self.workers_spin)
        lay.addLayout(form2)
        self.estimate = QLabel("")
        self.estimate.setStyleSheet(f"color: {theme.WARN};")
        lay.addWidget(self.estimate)
        row = QHBoxLayout()
        b = QPushButton("Load experiment preset…")
        b.clicked.connect(self._load_preset)
        row.addWidget(b)
        b = QPushButton("Save experiment preset…")
        b.clicked.connect(self._save_preset)
        row.addWidget(b)
        row.addStretch()
        self.run_btn = QPushButton("Run ▶")
        self.run_btn.setStyleSheet(f"QPushButton {{ background: {theme.ACCENT}; color: #14161A; font-weight: bold; padding: 6px 18px; }}"
                                   f"QPushButton:disabled {{ background: {theme.SURFACE}; color: #5F6670; }}")
        self.run_btn.clicked.connect(self.start)
        row.addWidget(self.run_btn)
        lay.addLayout(row)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        for s in (self.runs_spin, self.budget_spin, self.workers_spin):
            s.valueChanged.connect(self._update_estimate)
        self._mode_changed()
        return w

    def _mode_changed(self) -> None:
        gens = self.mode_combo.currentData() == "generations"
        self.budget_label.setText("Budget (generations)" if gens else "Budget (episodes)")
        if gens:
            self.budget_spin.setValue(self.base.max_generations)
        else:
            self.budget_spin.setValue(self.base.population_size * self.base.max_generations)
        self._update_estimate()

    def set_base(self, cfg: Config, label: str) -> None:
        self.base = cfg
        self.base_label_text = label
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
        self.base_summary.setPlainText(
            f"{self.base_label_text}\n{c.algorithm}, P={c.population_size}, G={c.max_generations}, elites={c.elitism}, "
            f"K={c.evaluation.episodes_per_eval}, seed policy={c.evaluation.seed_policy}\n"
            f"selection={c.selection.method} (k={c.selection.k}), crossover={c.crossover.method} (rate {c.crossover.rate}), "
            f"mutation={c.mutation.method} (p={c.mutation.rate}, σ={c.mutation.sigma}, {c.mutation.schedule})\n"
            f"network hidden={list(c.network.hidden)} {c.network.activation}; problem={c.problem.name}")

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
        self.table.setItem(r, 0, QTableWidgetItem(v.name))
        self.table.setItem(r, 1, QTableWidgetItem(format_overrides(v.overrides)))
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
            self.budget_label.setText("Budget (generations)" if exp.budget_mode == "generations" else "Budget (episodes)")
            self.budget_spin.setValue(exp.budget)
            self._set_variants(exp.variants)
        except Exception as exc:
            QMessageBox.warning(self, "Preset", f"Could not load {path}: {exc}")

    def build_experiment(self) -> Experiment:
        return Experiment(self.name_edit.text().strip() or "experiment", self.base.to_dict(), self.runs_spin.value(),
                          self.mode_combo.currentData(), self.budget_spin.value(), self.variants())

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

    # ================================================================ progress tab
    def _build_progress(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.total_bar = QProgressBar()
        self.total_bar.setFormat("%v / %m runs")
        lay.addWidget(self.total_bar)
        self.eta_label = QLabel("Not running")
        lay.addWidget(self.eta_label)
        self.variant_bars: dict[str, QProgressBar] = {}
        self.bars_layout = QVBoxLayout()
        lay.addLayout(self.bars_layout)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        lay.addWidget(self.log_view, 1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        lay.addWidget(self.cancel_btn, 0, Qt.AlignmentFlag.AlignRight)
        return w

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
        for b in self.variant_bars.values():
            b.setParent(None)
        self.variant_bars.clear()
        for v in exp.variants:
            b = QProgressBar()
            b.setRange(0, exp.runs)
            b.setFormat(f"{v.name}: %v / %m")
            self.bars_layout.addWidget(b)
            self.variant_bars[v.name] = b
        self.log_view.clear()
        self._t0 = time.time()
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.tabs.setCurrentIndex(1)
        t.start()

    def _on_progress(self, p: ExperimentProgress) -> None:
        self.total_bar.setValue(p.done)
        for name, n in p.per_variant.items():
            if name in self.variant_bars:
                self.variant_bars[name].setValue(n)
        el = time.time() - self._t0
        eta = el / p.done * (p.total - p.done) if p.done else 0
        self.eta_label.setText(f"Elapsed {el / 60:.1f} min · ETA {eta / 60:.1f} min")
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
        self.eta_label.setText(("Cancelled — partial results are shown" if cancelled else "Finished") +
                               f" in {(time.time() - self._t0) / 60:.1f} min")
        try:
            from ..experiments.runner import load_results

            res = [r for rs in load_results(out).values() for r in rs]
            if res and not cancelled:
                spe = sum(r["time_s"] for r in res) / max(1, sum(r["episodes"] for r in res))
                self.settings.setValue("sec_per_episode", spe)
        except Exception:
            pass
        self.open_results(out)

    # ================================================================ results tab
    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.partial_label = QLabel("")
        self.partial_label.setStyleSheet(f"color: {theme.WARN};")
        lay.addWidget(self.partial_label)
        split = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(split, 1)
        left = QWidget()
        tl = QVBoxLayout(left)
        tl.setContentsMargins(0, 0, 0, 0)
        self.summary_table = QTableWidget(0, len(report.SUMMARY_HEADER))
        self.summary_table.setHorizontalHeaderLabels(report.SUMMARY_HEADER)
        self.summary_table.verticalHeader().hide()
        self.summary_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.summary_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tl.addWidget(self.summary_table, 3)
        self.kw_label = QLabel("")
        self.kw_label.setWordWrap(True)
        tl.addWidget(self.kw_label)
        self.test_table = QTableWidget(0, len(report.TEST_HEADER))
        self.test_table.setHorizontalHeaderLabels(report.TEST_HEADER)
        self.test_table.verticalHeader().hide()
        self.test_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.test_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.test_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        tl.addWidget(self.test_table, 4)
        split.addWidget(left)
        figs = QWidget()
        fl = QVBoxLayout(figs)
        fl.setContentsMargins(0, 0, 0, 0)
        self.box_label = QLabel()
        self.conv_label = QLabel()
        for lab in (self.box_label, self.conv_label):
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lab.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            lab.setMinimumSize(200, 150)
            fl.addWidget(lab, 1)
        split.addWidget(figs)
        split.setSizes([640, 540])
        row = QHBoxLayout()
        b = QPushButton("Open output folder")
        b.clicked.connect(self._open_folder)
        row.addWidget(b)
        b = QPushButton("Copy summary as Markdown")
        b.clicked.connect(self._copy_md)
        row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self._pix: dict[str, QPixmap] = {}
        return w

    def open_results(self, out: Path) -> None:
        out = Path(out)
        try:
            report.analyze(out)
            a = report.analysis_of(out)
        except Exception as exc:
            QMessageBox.warning(self, "Results", f"Could not analyse {out}: {exc}")
            return
        self.current_out = out
        self.analysis = a
        self.partial_label.setText("Partial results — not all planned runs finished." if a.partial else "")
        rows = report.summary_rows(a)
        self.summary_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.summary_table.setItem(r, c, QTableWidgetItem(text))
        self.kw_label.setText("   ".join(
            f"Kruskal–Wallis{' (' + g + ')' if g else ''}: H = {h:.2f}, p = {p:.3g}" for g, h, p in a.kruskal))
        trows = report.test_rows(a)
        self.test_table.setRowCount(len(trows))
        for r, (row, t) in enumerate(zip(trows, a.tests)):
            for c, text in enumerate(row):
                it = QTableWidgetItem(text)
                if t.p_holm < 0.05:
                    it.setBackground(QColor(theme.OK).darker(260))
                    it.setForeground(QColor(theme.TEXT))
                self.test_table.setItem(r, c, it)
        self._pix = {"box": QPixmap(str(out / "boxplot.png")), "conv": QPixmap(str(out / "convergence.png"))}
        self.tabs.setCurrentIndex(2)
        QTimer.singleShot(0, self._rescale)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self) -> None:
        for key, lab in (("box", self.box_label), ("conv", self.conv_label)):
            pm = self._pix.get(key)
            if pm is not None and not pm.isNull():
                lab.setPixmap(pm.scaled(max(100, lab.width() - 8), max(100, lab.height() - 8),
                                        Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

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
