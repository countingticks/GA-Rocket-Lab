"""Main window: state machine (SPEC 6.3), layout (6.4), menus and shortcuts."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter,
                               QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from ..champion import load_champions
from ..config import Config
from ..ga.engine import episode_seed
from ..ga.history import GenerationStats
from ..paths import champions_dir, presets_dir, runs_dir
from ..sim.snapshot import CRASHED, LANDED, OUT_OF_BOUNDS, TIMEOUT, Snapshot
from . import theme
from .charts import DiversityChart, FitnessChart
from .champion_panel import ChampionPanel
from .control_panel import MODE_EDIT, MODE_LOCKED, MODE_TWEAK, ControlPanel
from .network_view import NetworkView
from .runs_tab import RunsTab
from .sim_view import (ROLE_BEST, ROLE_CHAMP0, ROLE_CROWD, ROLE_ELITE, SHOW_ALL, SHOW_BEST, SHOW_ELITES, SimView)
from .stats_bar import StatsBar
from .worker import TURBO, ChampionWorker, ReplayWorker, TrainWorker

log = logging.getLogger(__name__)

IDLE, RUNNING, PAUSED, FINISHING, FINISHED, REPLAY = "idle", "running", "paused", "finishing", "finished", "replay"
SPEEDS = [("1×", 1.0, "1"), ("4×", 4.0, "2"), ("16×", 16.0, "3"), ("Turbo", TURBO, "4")]
OUTCOME_TEXT = {LANDED: "landed", CRASHED: "crashed", OUT_OF_BOUNDS: "out of bounds", TIMEOUT: "timeout"}

SPEED_BUTTON_CSS = (f"QPushButton {{ padding: 4px 12px; border: 1px solid {theme.BORDER}; background: {theme.SURFACE}; }}"
                    f"QPushButton:checked {{ background: {theme.ACCENT}; color: #14161A; font-weight: bold; }}"
                    f"QPushButton:disabled {{ color: #5F6670; }}")
PRIMARY_CSS = (f"QPushButton {{ background: {theme.ACCENT}; color: #14161A; font-weight: bold; padding: 5px 14px; }}"
               f"QPushButton:disabled {{ background: {theme.SURFACE}; color: #5F6670; }}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("GA Rocket Lab")
        self.resize(1600, 900)
        self.setMinimumSize(1280, 720)
        self.settings = QSettings(os.environ.get("GA_RLAB_SETTINGS_ORG", "GA Rocket Lab"), "GA Rocket Lab")

        self.state = IDLE
        self.mode = "train"
        self.worker: TrainWorker | None = None
        self.replay_worker: ReplayWorker | None = None
        self.session = None
        self.run_cfg: Config = Config()  # config at Start
        self.cur_cfg: Config = Config()  # config with applied tweaks
        self.stats: list[GenerationStats] = []
        self.changes: list = []
        self.last_val = math.nan
        self.speed = 1.0
        self._prev_state = IDLE
        self._reset_after_finish = False
        self._discard_on_finish = False
        self._close_after_finish = False
        self._sim_backup: dict | None = None
        self._last_folder: str | None = None
        self._experiment_window = None
        self._idle_key = None
        self._idle_problem = None
        self._eff_text = ""
        self._gen_times: list[float] = []
        self.champ_worker: ChampionWorker | None = None
        self.champ_state = "stopped"  # stopped | running | paused
        self._train_best_genome = None
        self._champ_backup: dict | None = None
        self._champ_net_choice = 0
        self._champ_roles_n = 0
        self._champ_episode = 0

        self._build_ui()
        self._build_menus()
        self._connect()
        self._restore_settings()
        self._load_champions()
        self._set_state(IDLE)
        QTimer.singleShot(150, self._refresh_idle_preview)

    # ================================================================ construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.hsplit = QSplitter(Qt.Orientation.Horizontal)
        self.hsplit.setChildrenCollapsible(False)
        outer.addWidget(self.hsplit, 1)

        self.left_stack = QStackedWidget()
        self.panel = ControlPanel()
        self.left_stack.addWidget(self.panel)
        self.champ_panel = ChampionPanel()
        champ_scroll = QScrollArea()
        champ_scroll.setWidgetResizable(True)
        champ_scroll.setFrameShape(QFrame.Shape.NoFrame)
        champ_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        champ_scroll.setWidget(self.champ_panel)
        self.left_stack.addWidget(champ_scroll)
        self.left_stack.setMinimumWidth(300)
        self.hsplit.addWidget(self.left_stack)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 4, 4, 0)
        rl.setSpacing(4)
        self.vsplit = QSplitter(Qt.Orientation.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        rl.addWidget(self.vsplit)
        self.hsplit.addWidget(right)

        # --- top: mode bar + banner + sim
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(2)
        bar = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.btn_train = QPushButton("Train")
        self.btn_champion = QPushButton("Champion")
        for i, b in enumerate((self.btn_train, self.btn_champion)):
            b.setCheckable(True)
            b.setStyleSheet(SPEED_BUTTON_CSS)
            self.mode_group.addButton(b, i)
            bar.addWidget(b)
        self.btn_train.setChecked(True)
        bar.addStretch()
        bar.addWidget(QLabel("Show:"))
        self.show_group = QButtonGroup(self)
        for i, (txt, key) in enumerate((("All", SHOW_ALL), ("Elites", SHOW_ELITES), ("Best", SHOW_BEST))):
            b = QPushButton(txt)
            b.setCheckable(True)
            b.setStyleSheet(SPEED_BUTTON_CSS)
            b.setToolTip({"all": "Draw the whole population.", "elites": "Draw only the elites and the best.",
                          "best": "Draw only the best individual."}[key])
            b.clicked.connect(lambda _=False, k=key: self.sim.set_filter(k))
            self.show_group.addButton(b, i)
            bar.addWidget(b)
            if key == SHOW_ALL:
                b.setChecked(True)
        tl.addLayout(bar)

        self.replay_banner = QFrame()
        self.replay_banner.setStyleSheet(f"QFrame {{ background: rgba(255,216,77,0.20); border: 1px solid {theme.WARN}; }}")
        bl = QHBoxLayout(self.replay_banner)
        bl.setContentsMargins(8, 4, 8, 4)
        self.replay_label = QLabel("")
        self.replay_label.setStyleSheet(f"color: {theme.TEXT}; font-weight: bold; border: none; background: transparent;")
        self.btn_replay_again = QPushButton("Replay again")
        self.btn_replay_exit = QPushButton("Exit replay (Esc)")
        bl.addWidget(self.replay_label, 1)
        bl.addWidget(self.btn_replay_again)
        bl.addWidget(self.btn_replay_exit)
        self.replay_banner.hide()
        tl.addWidget(self.replay_banner)

        self.sim = SimView()
        self.sim.setMinimumHeight(300)
        tl.addWidget(self.sim, 1)
        self.vsplit.addWidget(top)

        self.stats_bar = StatsBar()
        self.vsplit.addWidget(self.stats_bar)

        self.tabs = QTabWidget()
        self.fitness = FitnessChart()
        self.diversity = DiversityChart()
        self.runs_tab = RunsTab()
        self.network = NetworkView()
        self.tabs.addTab(self.fitness, "Fitness")
        self.tabs.addTab(self.diversity, "Diversity")
        self.tabs.addTab(self.network, "Network")
        self.tabs.addTab(self.runs_tab, "Runs")
        self.tabs.setMinimumHeight(180)
        self.vsplit.addWidget(self.tabs)
        self.vsplit.setStretchFactor(0, 6)
        self.vsplit.setStretchFactor(1, 0)
        self.vsplit.setStretchFactor(2, 4)
        self.vsplit.setCollapsible(1, False)
        self.hsplit.setStretchFactor(0, 0)
        self.hsplit.setStretchFactor(1, 1)
        self.hsplit.setSizes([340, 1260])

        # --- transport bar
        tb = QFrame()
        tb.setStyleSheet(f"QFrame#transport {{ background: {theme.PANEL}; border-top: 1px solid {theme.BORDER}; }}")
        tb.setObjectName("transport")
        tl2 = QHBoxLayout(tb)
        tl2.setContentsMargins(8, 6, 8, 6)
        self.btn_start = QPushButton("▶ Start")
        self.btn_start.setStyleSheet(PRIMARY_CSS)
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_next = QPushButton("⏭ Next gen")
        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_reset = QPushButton("⟲ Reset")
        for b, tip in ((self.btn_start, "Start training (Space)"), (self.btn_pause, "Pause / resume (Space)"),
                       (self.btn_next, "Run exactly one generation, then pause (N)"),
                       (self.btn_stop, "Stop and compute the final score (Ctrl+.)"),
                       (self.btn_reset, "Back to the initial state (Ctrl+R)")):
            b.setToolTip(tip)
            tl2.addWidget(b)
        tl2.addSpacing(16)
        self.speed_group = QButtonGroup(self)
        self.speed_buttons: list[QPushButton] = []
        for i, (txt, val, key) in enumerate(SPEEDS):
            b = QPushButton(txt)
            b.setCheckable(True)
            b.setStyleSheet(SPEED_BUTTON_CSS)
            b.setToolTip(f"Simulation speed (key {key})" + (": no drawing, fastest training" if val == TURBO else ""))
            self.speed_group.addButton(b, i)
            self.speed_buttons.append(b)
            tl2.addWidget(b)
        self.speed_buttons[0].setChecked(True)
        tl2.addSpacing(16)
        self.final_progress = QProgressBar()
        self.final_progress.setMaximumWidth(180)
        self.final_progress.hide()
        tl2.addWidget(self.final_progress)
        tl2.addStretch()
        tl2.addWidget(QLabel("Replay gen"))
        self.replay_spin = QSpinBox()
        self.replay_spin.setRange(0, 0)
        self.replay_spin.setToolTip("Generation whose best individual will be replayed.")
        tl2.addWidget(self.replay_spin)
        self.replay_val = QCheckBox("on validation seed")
        self.replay_val.setToolTip("Replay on a validation seed instead of the generation's own terrain.")
        tl2.addWidget(self.replay_val)
        self.btn_replay = QPushButton("🎬 Replay")
        self.btn_replay.setToolTip("Replay the best individual of the chosen generation (R)")
        tl2.addWidget(self.btn_replay)
        outer.addWidget(tb)

        self.status_label = QLabel("Ready")
        self.statusBar().addWidget(self.status_label, 1)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self.act_load = m.addAction("Load config…", self.load_config_file, QKeySequence("Ctrl+O"))
        self.act_save = m.addAction("Save config as…", self.save_config_file, QKeySequence("Ctrl+S"))
        m.addAction("Open runs folder", self.open_runs_folder)
        m.addSeparator()
        m.addAction("Exit", self.close)

        m = mb.addMenu("&Run")
        self.act_start = self._action(m, "Start", self.on_start, "")
        self.act_pause = self._action(m, "Pause / Resume", self.on_pause_toggle, "")
        self.act_space = self._action(m, "Start / Pause / Resume", self.on_space, "Space")
        self.act_next = self._action(m, "Next generation", self.on_next, "N")
        self.act_stop = self._action(m, "Stop", self.on_stop, "Ctrl+.")
        self.act_reset = self._action(m, "Reset", self.on_reset, "Ctrl+R")
        m.addSeparator()
        self.act_replay = self._action(m, "Replay best", self.on_replay, "R")
        self.act_exit_replay = self._action(m, "Exit replay", self.on_exit_replay, "Esc")
        m.addSeparator()
        self.speed_actions = []
        for i, (txt, val, key) in enumerate(SPEEDS):
            a = self._action(m, f"Speed {txt}", lambda _=False, i=i: self.speed_buttons[i].click(), key)
            self.speed_actions.append(a)

        m = mb.addMenu("&View")
        self.act_trails = m.addAction("Show trails of best")
        self.act_trails.setCheckable(True)
        self.act_trails.toggled.connect(lambda on: (setattr(self.sim, "show_trails", on), self.sim.request_repaint()))
        m.addAction("Reset layout", self.reset_layout)

        m = mb.addMenu("&Experiment")
        m.addAction("Open experiment window…", self.open_experiment_window, QKeySequence("Ctrl+E"))
        m.addAction("Open past experiment…", self.open_past_experiment)

        m = mb.addMenu("&Help")
        m.addAction("Shortcuts", self.show_shortcuts)
        m.addAction("About", self.show_about)

    def _action(self, menu, text, slot, shortcut) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _connect(self) -> None:
        self.btn_start.clicked.connect(self.on_start)
        self.btn_pause.clicked.connect(self.on_pause_toggle)
        self.btn_next.clicked.connect(self.on_next)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_reset.clicked.connect(self.on_reset)
        self.btn_replay.clicked.connect(self.on_replay)
        self.btn_replay_again.clicked.connect(self.on_replay)
        self.btn_replay_exit.clicked.connect(self.on_exit_replay)
        self.speed_group.idClicked.connect(self._on_speed)
        self.panel.config_edited.connect(self._on_panel_edited)
        self.panel.request_preset.connect(self.load_preset)
        self.panel.request_defaults.connect(lambda: self.panel.set_config(Config()))
        self.panel.advanced_changed.connect(lambda on: self.settings.setValue("advanced", on))
        self.runs_tab.overlays_changed.connect(self.fitness.set_overlays)
        self.runs_tab.load_config_requested.connect(self.panel.set_config)
        self.runs_tab.can_load_config = lambda: self.state in (IDLE,)
        self.tabs.currentChanged.connect(lambda i: self.settings.setValue("tab", i))
        self.mode_group.idClicked.connect(self._on_mode)
        cp = self.champ_panel
        cp.selection_changed.connect(self._on_champ_selection)
        cp.new_terrain_changed.connect(lambda _: self._restart_champion())
        cp.weather_changed.connect(lambda w: self.champ_worker and self.champ_worker.set_weather(w))
        cp.apply_now.connect(lambda: self.champ_worker and self.champ_worker.apply_now())
        cp.counters_reset.connect(self._update_champion_stats)
        cp.request_add_best.connect(self._add_best_champion)
        self.network.combo.currentIndexChanged.connect(self._on_net_choice)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._refresh_idle_preview)

    # ================================================================ state machine
    def _set_state(self, st: str) -> None:
        self.state = st
        s = st
        run_or_pause = s in (RUNNING, PAUSED)
        self.btn_start.setEnabled(s == IDLE and not self.panel.errors())
        self.btn_pause.setEnabled(run_or_pause)
        self.btn_pause.setText("▶ Resume" if s == PAUSED else "⏸ Pause")
        self.btn_next.setEnabled(s == PAUSED)
        self.btn_stop.setEnabled(run_or_pause or s == FINISHING)
        self.btn_stop.setText("✖ Cancel" if s == FINISHING else "⏹ Stop")
        self.btn_stop.setToolTip("Skip the final score" if s == FINISHING else "Stop and compute the final score (Ctrl+.)")
        self.btn_reset.setEnabled(s in (PAUSED, FINISHED))
        can_replay = s in (PAUSED, FINISHED) and len(self.stats) > 0
        self.btn_replay.setEnabled(can_replay)
        self.replay_spin.setEnabled(can_replay)
        self.replay_val.setEnabled(can_replay)
        self.btn_champion.setEnabled(s in (IDLE, PAUSED, FINISHED))
        self.btn_champion.setToolTip("" if self.btn_champion.isEnabled() else "Pause training first")
        for b in self.speed_buttons:
            b.setEnabled(s != FINISHING)
        self.final_progress.setVisible(s == FINISHING)
        self.replay_banner.setVisible(s == REPLAY)
        self.act_start.setEnabled(s == IDLE)
        self.act_pause.setEnabled(run_or_pause)
        self.act_next.setEnabled(s == PAUSED)
        self.act_stop.setEnabled(run_or_pause or s == FINISHING)
        self.act_reset.setEnabled(s in (PAUSED, FINISHED))
        self.act_replay.setEnabled(can_replay)
        self.act_exit_replay.setEnabled(s == REPLAY)
        self.act_load.setEnabled(s == IDLE)
        if s == IDLE:
            self.panel.set_mode(MODE_EDIT)
            self.panel.set_reference(None)
        elif s == PAUSED:
            self.panel.set_mode(MODE_TWEAK)
            self.panel.set_reference(self.cur_cfg)
        else:
            self.panel.set_mode(MODE_LOCKED)
            self.panel.set_reference(None)
        if self.mode == "champion":
            self._champion_transport()
        else:
            self._update_banner()

    def _update_banner(self) -> None:
        if self.mode == "champion":
            return
        s = self.state
        sim = self.sim
        if s == IDLE:
            sim.set_banner("Press Start (Space)")
        elif s == RUNNING and self.speed == TURBO and self.worker is not None:
            sim.set_banner("TURBO — rendering paused", dim=True)
        elif s == FINISHING:
            sim.set_banner("Evaluating final score… (%d episodes)" % self.run_cfg.evaluation.final_episodes, dim=True)
        elif s == FINISHED:
            h = self.session.history if self.session else None
            if h is not None and h.final_score is not None:
                tag = "" if h.solved is None else (" — SOLVED ✓" if h.solved else " — not solved")
                sim.set_banner(f"Final score {h.final_score:.1f}{tag}", dim=True,
                               sub="Press Reset (Ctrl+R) for a new run, or Replay (R) to watch an individual")
            else:
                sim.set_banner("Run ended", dim=True, sub="No final score was computed")
        elif s == REPLAY:
            sim.set_banner(None)
        else:
            sim.set_banner(None)

    def status(self, text: str) -> None:
        self.status_label.setText(text)

    # ================================================================ actions
    def _on_panel_edited(self) -> None:
        self.settings.setValue("config", self.panel.config().to_json())
        if self.state == IDLE:
            self.btn_start.setEnabled(not self.panel.errors())
            self._idle_timer.start(500)
        elif self.state == PAUSED:
            pass

    def on_start(self) -> None:
        if self.mode == "champion":
            if self.champ_state == "stopped":
                self._restart_champion()
            return
        if self.state != IDLE:
            return
        errs = self.panel.errors()
        if errs:
            self.status("Fix the settings first: " + errs[0])
            return
        cfg = self.panel.config()
        self.run_cfg = self.cur_cfg = cfg
        self.settings.setValue("config", cfg.to_json())
        self.stats, self.changes, self.last_val = [], [], math.nan
        self._gen_times = []
        self.fitness.clear()
        self.diversity.set_stats([])
        self.stats_bar.reset()
        self.replay_spin.setRange(0, 0)
        self.sim.clear()
        self.sim.fade_enabled = True
        self.sim.max_gen = cfg.max_generations
        self.sim.gen = 0
        w = TrainWorker(cfg, self.speed)
        self.worker = w
        w.frame.connect(self._on_train_frame)
        w.generation_started.connect(self._on_gen_started)
        w.generation_done.connect(self._on_gen_done)
        w.change_applied.connect(self._on_change_applied)
        w.progress.connect(self._on_final_progress)
        w.run_finished.connect(self._on_run_finished)
        w.session_ready.connect(self._on_session_ready)
        w.error.connect(self._on_worker_error)
        w.speed_report.connect(self._on_speed_report)
        w.state_changed.connect(self._on_worker_state)
        w.finished.connect(self._on_thread_finished)
        self._set_state(RUNNING)
        self.status("Starting…")
        w.start()

    def on_space(self) -> None:
        """Space: Start in Idle (or stopped Champion mode), otherwise pause / resume."""
        if self.mode == "champion":
            (self.on_start if self.champ_state == "stopped" else self.on_pause_toggle)()
        elif self.state == IDLE:
            self.on_start()
        elif self.state in (RUNNING, PAUSED):
            self.on_pause_toggle()

    def on_pause_toggle(self) -> None:
        if self.mode == "champion":
            w = self.champ_worker
            if w is not None and self.champ_state == "running":
                w.pause()
                self.champ_state = "paused"
            elif w is not None and self.champ_state == "paused":
                w.resume()
                self.champ_state = "running"
            self._champion_transport()
            return
        if self.state == RUNNING and self.worker:
            self.worker.pause()
            self._set_state(PAUSED)
            self.status("Paused — you can change the operators; press Resume to apply")
        elif self.state == PAUSED and self.worker:
            if not self._apply_tweaks():
                return
            self.worker.resume()
            self._set_state(RUNNING)

    def on_next(self) -> None:
        if self.mode == "champion":
            return
        if self.state != PAUSED or not self.worker:
            return
        if not self._apply_tweaks():
            return
        self.worker.next_generation()
        self._set_state(RUNNING)

    def _apply_tweaks(self) -> bool:
        errs = self.panel.errors()
        if errs:
            self.status("Fix the settings first: " + errs[0])
            return False
        new = self.panel.config()
        if new.diff(self.cur_cfg) and self.worker:
            self.worker.set_pending(new)
            self.cur_cfg = new
        return True

    def on_stop(self) -> None:
        if self.mode == "champion":
            self._stop_champion_worker()
            self.champ_state = "stopped"
            self._champion_transport()
            self.sim.set_banner("Stopped — press Start (Space)")
            return
        if self.state == FINISHING and self.worker:
            self.worker.cancel_final()
            return
        if self.state in (RUNNING, PAUSED) and self.worker:
            self.worker.stop()
            self._set_state(FINISHING)
            self.final_progress.setRange(0, 0)

    def on_reset(self) -> None:
        if self.mode == "champion":
            return
        if self.state == FINISHED:
            self._go_idle()
        elif self.state == PAUSED and self.worker:
            if QMessageBox.question(self, "Reset", "Stop and save this run?") != QMessageBox.StandardButton.Yes:
                return
            self._reset_after_finish = True
            self.worker.stop()
            self._set_state(FINISHING)
            self.final_progress.setRange(0, 0)

    def _go_idle(self) -> None:
        self.worker = None
        self.session = None
        self.stats, self.changes, self.last_val = [], [], math.nan
        self.fitness.clear()
        self.diversity.set_stats([])
        self.stats_bar.reset()
        self.runs_tab.clear_live()
        self.sim.clear()
        self.sim.speed_text = ""
        self._set_state(IDLE)
        self.status("Ready")
        self._idle_key = None
        self._refresh_idle_preview()

    # ---- speed
    def _on_speed(self, i: int) -> None:
        self.speed = SPEEDS[i][1]
        self.settings.setValue("speed", i)
        self.sim.speed_text = SPEEDS[i][0]
        self.sim.effective_text = ""
        if self.worker is not None:
            self.worker.set_speed(self.speed)
        if self.replay_worker is not None:
            self.replay_worker.set_speed(self.speed)
        if self.champ_worker is not None:
            self.champ_worker.set_speed(self.speed)
        self._update_banner()
        self.sim.request_repaint()

    def _on_speed_report(self, eff: float) -> None:
        if self.speed != TURBO and self.state == RUNNING:
            if eff < 0.85 * self.speed:
                self.sim.effective_text = f"effective {eff:.1f}×"
            else:
                self.sim.effective_text = ""
        else:
            self.sim.effective_text = ""

    # ---- worker signals
    def _on_session_ready(self, session) -> None:
        self.session = session
        self.runs_tab.set_live(session.history.name, self.run_cfg, str(session.folder) if session.folder else None)

    def _on_worker_state(self, st: str) -> None:
        if self.worker is None:
            return
        if st == "running" and self.state == PAUSED and not self.worker.is_paused:
            self._set_state(RUNNING)
        elif st == "paused" and self.state == RUNNING and self.worker.is_paused:
            self._set_state(PAUSED)  # e.g. after "Next gen" the worker pauses itself
            self.status("Paused — you can change the operators; press Resume to apply")

    def _on_gen_started(self, gen: int, n_elite: int, best) -> None:
        p = self.run_cfg.population_size
        roles = np.full(p, ROLE_CROWD, dtype=np.int64)
        if n_elite > 0 and best is not None:
            roles[0] = ROLE_BEST
            roles[1:n_elite] = ROLE_ELITE
        self.sim.set_roles(roles)
        self.sim.gen = gen
        self.sim.max_gen = self.cur_cfg.max_generations
        self._train_best_genome = best
        self._show_train_network()

    def _on_gen_done(self, s: GenerationStats) -> None:
        self.stats.append(s)
        if not math.isnan(s.val_score):
            self.last_val = s.val_score
        self.fitness.set_stats(self.stats)
        self.diversity.set_stats(self.stats)
        self.stats_bar.show_stats(s, self.last_val)
        self.replay_spin.setRange(0, len(self.stats) - 1)
        self.replay_spin.setValue(len(self.stats) - 1)
        self._gen_times.append(s.wall_time_s)
        spg = ""
        if len(self._gen_times) >= 2:
            k = min(5, len(self._gen_times) - 1)
            spg = f" — {(self._gen_times[-1] - self._gen_times[-1 - k]) / k:.1f} s/gen"
        if self.state == RUNNING:
            self.status(f"Running — generation {s.gen + 1}/{self.cur_cfg.max_generations}{spg}")
        elif self.state == PAUSED:
            self.status(f"Paused after generation {s.gen} — change operators and press Resume" + spg)
        self.runs_tab.update_live(len(self.stats), s.best_ever, s.wall_time_s, bool(self.changes))
        if self.state == PAUSED:
            self._set_state(PAUSED)

    def _on_change_applied(self, ch) -> None:
        self.changes.append(ch)
        self.fitness.set_changes(self.changes)
        self.status(f"Applied from generation {ch.gen}: {ch.label()}")

    def _on_final_progress(self, i: int, n: int) -> None:
        self.final_progress.setRange(0, n)
        self.final_progress.setValue(i)

    def _on_run_finished(self, history, folder) -> None:
        self._last_folder = folder
        if self.state != FINISHED:
            self._set_state(FINISHED)
        self.runs_tab.clear_live()
        self.runs_tab.reload()
        if history is not None and history.final_score is not None:
            self.status(f"Finished — final score {history.final_score:.1f}" + (" — SOLVED" if history.solved else ""))
        else:
            self.status("Run ended without a final score")
        self.sim.speed_text = ""

    def _on_thread_finished(self) -> None:
        if self._discard_on_finish and self._last_folder:
            shutil.rmtree(self._last_folder, ignore_errors=True)
            self.runs_tab.reload()
        if self._reset_after_finish:
            self._reset_after_finish = False
            self._go_idle()
        if self._close_after_finish:
            self.close()

    def _on_worker_error(self, msg: str) -> None:
        log.error("worker error: %s", msg)
        QMessageBox.warning(self, "Error", msg)

    # ================================================================ idle preview
    def _refresh_idle_preview(self) -> None:
        if self.state != IDLE or self.mode != "train":
            return
        cfg = self.panel.config()
        if self.panel.errors():
            return
        key = (cfg.population_size, cfg.seed, cfg.network.hidden, cfg.network.activation, cfg.network.init_scale,
               cfg.problem.gravity, cfg.problem.enable_wind, cfg.problem.wind_power, cfg.problem.turbulence_power,
               cfg.evaluation.seed_policy)
        if key == self._idle_key:
            self._update_banner()
            return
        self._idle_key = key
        try:
            from ..problems.lunar_lander import LunarLander, lander_snapshot
            from ..sim.population_runner import Group, Lockstep

            if self._idle_problem is not None:
                self._idle_problem.close()
            prob = LunarLander(cfg)
            self._idle_problem = prob
            rng = np.random.Generator(np.random.PCG64(cfg.seed))
            pop = prob.init_population(cfg.population_size, rng)
            envs = prob.envs(len(pop))
            for e in envs:
                prob.prepare_env(e)
            run = Lockstep(envs, [Group(prob.mlp, pop)], prob.classify)
            run.reset([episode_seed(cfg.seed, 0, 0)] * len(pop))
            snap = lander_snapshot(run, True, 0)
            self.sim.clear()
            self.sim.max_gen = cfg.max_generations
            self.sim.gen = 0
            self.sim.set_roles(np.zeros(len(pop), dtype=np.int64))
            self.sim.set_snapshot(snap)
            self.sim.speed_text = ""
            self._update_banner()
        except Exception as exc:  # preview is cosmetic; never block the UI on it
            log.warning("idle preview failed: %s", exc)

    # ================================================================ replay
    def _genome_for_gen(self, gen: int):
        if self.session is None:
            return None
        hof = self.session.history.hall_of_fame
        return hof[gen] if 0 <= gen < len(hof) else None

    def on_replay(self) -> None:
        if self.mode == "champion":
            return
        if self.state not in (PAUSED, FINISHED, REPLAY):
            return
        gen = self.replay_spin.value()
        genome = self._genome_for_gen(gen)
        if genome is None or gen >= len(self.stats):
            return
        if self.state != REPLAY:
            self._prev_state = self.state
            self._sim_backup = dict(snap=self.sim.snap, terrain=self.sim.terrain, roles=self.sim.roles.copy(),
                                    gen=self.sim.gen, fade=self.sim.fade_enabled, filter=self.sim.filter)
        self._stop_replay_worker()
        cfg = self.run_cfg
        if self.replay_val.isChecked():
            seed = 1_000_000
        else:
            seed = episode_seed(cfg.seed, 0 if cfg.evaluation.seed_policy == "fixed" else gen, 0)
        self._replay_gen = gen
        self.sim.clear()
        self.sim.fade_enabled = False
        self.sim.set_filter(SHOW_ALL)
        self.sim.set_roles(np.array([ROLE_BEST]))
        self.sim.gen = gen
        self.sim.set_banner(None)
        self.replay_label.setText(f"REPLAY — best of generation {gen} — score {self.stats[gen].best:.1f}")
        self.network.set_network(cfg.network.hidden, cfg.network.activation, genome, f"Replay: best of generation {gen}")
        w = ReplayWorker(cfg, genome, seed, self.speed)
        self.replay_worker = w
        w.frame.connect(self._on_replay_frame)
        w.finished_score.connect(self._on_replay_done)
        w.error.connect(self._on_worker_error)
        self._set_state(REPLAY)
        w.start()

    def _on_replay_done(self, score: float, outcome: int) -> None:
        self.replay_label.setText(
            f"REPLAY — best of generation {self._replay_gen} — score {self.stats[self._replay_gen].best:.1f}"
            f" — this episode: {score:.1f} ({OUTCOME_TEXT.get(outcome, '?')})")

    def _stop_replay_worker(self) -> None:
        w = self.replay_worker
        if w is not None:
            w.stop()
            w.wait(3000)
            w.deleteLater()
            self.replay_worker = None

    def on_exit_replay(self) -> None:
        if self.state != REPLAY:
            return
        self._stop_replay_worker()
        b = self._sim_backup or {}
        self.sim.clear()
        self.sim.fade_enabled = b.get("fade", True)
        if b.get("terrain") is not None:
            self.sim.terrain = b["terrain"]
        self.sim.set_roles(b.get("roles", np.zeros(0, dtype=np.int64)))
        self.sim.gen = b.get("gen", 0)
        if b.get("snap") is not None:
            self.sim.snap = b["snap"]
        self.sim.request_repaint()
        self._show_train_network()
        self._set_state(self._prev_state)

    # ================================================================ misc UI actions
    def _load_champions(self) -> None:
        champs, warns = load_champions(champions_dir())
        raw = self.settings.value("champions_checked")
        checked = None
        if raw:
            try:
                checked = set(json.loads(raw))
            except Exception:
                checked = None
        self.champ_panel.set_champions(champs, checked)
        try:
            w = json.loads(self.settings.value("champion_weather", "{}"))
            if w:
                self.champ_panel.set_weather(w)
        except Exception:
            pass
        self.champ_panel.new_terrain.setChecked(str(self.settings.value("champ_new_terrain", "true")).lower() == "true")
        self.champ_panel.crowd_check.setChecked(str(self.settings.value("champ_crowd", "true")).lower() == "true")
        try:
            self.champ_panel.crowd_spin.setValue(int(self.settings.value("champ_crowd_n", 49)))
        except Exception:
            pass
        if warns:
            self.status("; ".join(warns))
        if not champs:
            self.status("No champion files found in champions/ — train one and use Runs → Save champion…")

    # ================================================================ champion mode
    def _on_mode(self, i: int) -> None:
        if i == 1 and self.mode == "train":
            if self.state not in (IDLE, PAUSED, FINISHED):
                self.btn_train.setChecked(True)
                return
            self._enter_champion_mode()
        elif i == 0 and self.mode == "champion":
            self._leave_champion_mode()

    def _enter_champion_mode(self) -> None:
        self._idle_timer.stop()
        self._champ_backup = dict(snap=self.sim.snap, terrain=self.sim.terrain, roles=self.sim.roles.copy(),
                                  gen=self.sim.gen, fade=self.sim.fade_enabled)
        self.mode = "champion"
        self.left_stack.setCurrentIndex(1)
        if self.speed == TURBO:
            self.speed_buttons[2].click()
        self.sim.fade_enabled = False
        self.sim.clear()
        self.sim.info_text = ""
        self.sim.set_banner(None)
        self.stats_bar.reset()
        self.champ_panel.set_episode(0)
        self.settings.setValue("mode", "champion")
        self._restart_champion()

    def _leave_champion_mode(self) -> None:
        self._stop_champion_worker()
        self.champ_state = "stopped"
        self.mode = "train"
        self.left_stack.setCurrentIndex(0)
        b = self._champ_backup or {}
        self.sim.info_text = None
        self.sim.clear()
        self.sim.fade_enabled = b.get("fade", True)
        if b.get("terrain") is not None:
            self.sim.terrain = b["terrain"]
        self.sim.set_roles(b.get("roles", np.zeros(0, dtype=np.int64)))
        self.sim.gen = b.get("gen", 0)
        if b.get("snap") is not None:
            self.sim.snap = b["snap"]
        self.sim.speed_text = [x[0] for x in SPEEDS if x[1] == self.speed][0]
        self.sim.request_repaint()
        if self.stats:
            self.stats_bar.show_stats(self.stats[-1], self.last_val)
        else:
            self.stats_bar.reset()
        self.network.combo.hide()
        self._show_train_network()
        self.status("Ready" if self.state == IDLE else "Back in Train mode")
        self._set_state(self.state)
        if self.state == IDLE:
            self._idle_key = None
            self._refresh_idle_preview()
        self.settings.setValue("mode", "train")

    def _stop_champion_worker(self) -> None:
        w = self.champ_worker
        if w is not None:
            w.stop()
            w.wait(5000)
            w.deleteLater()
            self.champ_worker = None

    def _on_champ_selection(self) -> None:
        self._refresh_network_choices()
        if self.mode == "champion":
            self._restart_champion()

    def _restart_champion(self) -> None:
        if self.mode != "champion":
            return
        self._stop_champion_worker()
        champs = self.champ_panel.checked_champions()
        self.champ_state = "stopped"
        if not champs:
            self.sim.clear()
            self.sim.set_banner("Tick at least one champion in the list", sub="Add champion files with “Add from file…”")
            self._champion_transport()
            self.stats_bar.reset()
            return
        self.sim.set_banner(None)
        self.sim.clear()
        self.champ_panel.results.clear()
        self.champ_panel._refresh_results()
        crowd = self.champ_panel.crowd_count()
        k = len(champs)
        roles = np.full(k + crowd, ROLE_CROWD, dtype=np.int64)
        roles[:k] = [ROLE_CHAMP0 + i for i in range(k)]
        self.sim.champ_colors = list(theme.SERIES_COLORS)
        self.sim.set_roles(roles)
        self.sim.set_filter(SHOW_ALL)
        self.show_group.button(0).setChecked(True)
        w = ChampionWorker(champs, self.champ_panel.weather(), self.champ_panel.new_terrain.isChecked(), crowd, self.speed)
        self.champ_worker = w
        self.champ_state = "running"
        w.frame.connect(self._on_champion_frame)
        w.episode_started.connect(self._on_episode_started)
        w.episode_result.connect(self._on_episode_result)
        w.error.connect(self._on_worker_error)
        w.speed_report.connect(self._on_speed_report)
        self._refresh_network_choices()
        self._champion_transport()
        self._update_champion_stats()
        w.start()
        self.status(f"Champion mode — {k} champion(s), {crowd} crowd rockets")

    def _champion_transport(self) -> None:
        st = self.champ_state
        self.btn_start.setEnabled(st == "stopped" and bool(self.champ_panel.checked_indices()))
        self.btn_pause.setEnabled(st in ("running", "paused"))
        self.btn_pause.setText("▶ Resume" if st == "paused" else "⏸ Pause")
        self.btn_next.setEnabled(False)
        self.btn_stop.setEnabled(st in ("running", "paused"))
        self.btn_stop.setText("⏹ Stop")
        self.btn_reset.setEnabled(False)
        self.btn_replay.setEnabled(False)
        self.replay_spin.setEnabled(False)
        self.replay_val.setEnabled(False)
        self.final_progress.hide()
        self.replay_banner.hide()
        self.btn_champion.setEnabled(True)
        self.speed_buttons[3].setEnabled(False)
        for b in self.speed_buttons[:3]:
            b.setEnabled(True)
        self.act_start.setEnabled(st == "stopped")
        self.act_pause.setEnabled(st in ("running", "paused"))
        self.act_next.setEnabled(False)
        self.act_stop.setEnabled(st in ("running", "paused"))
        self.act_reset.setEnabled(False)
        self.act_replay.setEnabled(False)
        self.act_exit_replay.setEnabled(False)

    def _on_champion_frame(self, snap: Snapshot) -> None:
        if self.mode != "champion" or self.sender() is not self.champ_worker:
            return  # a late frame from a worker that was already stopped
        self.sim.set_snapshot(snap)
        st = snap.state
        self.sim.info_text = (f"Episode #{self._champ_episode}  Step {snap.step}/1000  Flying {int((st == -1).sum())}  "
                              f"Landed {int((st == LANDED).sum())}  "
                              f"Crashed {int(((st == CRASHED) | (st == OUT_OF_BOUNDS)).sum())}")
        self._update_network_from_snapshot(snap)

    def _on_episode_started(self, n: int, weather_changed: bool) -> None:
        self._champ_episode = n
        self.champ_panel.set_episode(n)
        self.champ_panel.mark_weather_applied(weather_changed)
        self._update_champion_stats()

    def _on_episode_result(self, res) -> None:
        self.champ_panel.add_results(res)
        self._update_champion_stats()

    def _update_champion_stats(self) -> None:
        if self.mode != "champion":
            return
        rows = self.champ_panel.result_rows()
        cells: list[tuple[str, str, str | None]] = [("EPISODE", f"#{self._champ_episode}", None)]
        for name, color, n, landed, mean in rows[:3]:
            short = name if len(name) <= 14 else name[:13] + "…"
            cells.append((f"{short} — LANDED", f"{landed}/{n}", color))
            cells.append((f"{short} — MEAN", "–" if n == 0 else f"{mean:.1f}", theme.OK if n and mean >= 200 else None))
        self.stats_bar.show_champion_summary(cells)

    def _add_best_champion(self) -> None:
        if self.session is None:
            QMessageBox.information(self, "Champion", "Start a training run first (pause it or let it finish).")
            return
        c = self.session.best_champion()
        if c is None:
            QMessageBox.information(self, "Champion", "The current run has no validated individual yet.")
            return
        self.champ_panel.add_champion(c)

    # ---- network view
    def _refresh_network_choices(self) -> None:
        combo = self.network.combo
        combo.blockSignals(True)
        combo.clear()
        if self.mode == "champion":
            champs = self.champ_panel.checked_champions()
            for c in champs:
                combo.addItem(c.name)
            combo.setVisible(combo.count() > 1)
            combo.setCurrentIndex(min(self._champ_net_choice, max(0, combo.count() - 1)))
            if champs:
                c = champs[max(0, combo.currentIndex())]
                self.network.set_network(c.hidden, c.activation, c.genome, c.name)
            else:
                self.network.set_network((16,), "tanh", None)
        combo.blockSignals(False)

    def _on_net_choice(self, i: int) -> None:
        if self.mode == "champion" and i >= 0:
            self._champ_net_choice = i
            champs = self.champ_panel.checked_champions()
            if i < len(champs):
                c = champs[i]
                self.network.set_network(c.hidden, c.activation, c.genome, c.name)

    def _network_visible(self) -> bool:
        return self.tabs.currentWidget() is self.network

    def _update_network_from_snapshot(self, snap: Snapshot) -> None:
        if not self._network_visible():
            return
        if self.mode == "champion":
            i = max(0, self.network.combo.currentIndex())
            if i < len(snap.obs):
                self.network.update_obs(snap.obs[i], True)
        elif self.network.genome is not None:
            self.network.update_obs(snap.obs[0], self.speed != TURBO)

    def _show_train_network(self) -> None:
        cfg = self.run_cfg if self.state != IDLE else self.panel.config()
        g = self._train_best_genome
        if g is not None:
            self.network.set_network(cfg.network.hidden, cfg.network.activation, g, "Best individual of the previous generation")
        else:
            self.network.set_network(cfg.network.hidden, cfg.network.activation, None,
                                     "No best individual yet (generation 0)")

    def _on_train_frame(self, snap: Snapshot) -> None:
        if self.mode != "train" or self.state == REPLAY:
            return
        self.sim.set_snapshot(snap)
        if self._network_visible() and self._train_best_genome is not None and len(snap.obs):
            self.network.update_obs(snap.obs[0], self.speed != TURBO)

    def _on_replay_frame(self, snap: Snapshot) -> None:
        if self.state != REPLAY or self.sender() is not self.replay_worker:
            return
        self.sim.set_snapshot(snap)
        if self._network_visible():
            self.network.update_obs(snap.obs[0], True)

    def load_preset(self, path: str) -> None:
        try:
            self.panel.set_config(Config.load(path))
        except Exception as exc:
            QMessageBox.warning(self, "Preset", f"Could not load {path}: {exc}")

    def load_config_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load config", str(presets_dir()), "Config (*.json)")
        if path:
            self.load_preset(path)

    def save_config_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save config", str(presets_dir() / "my_config.json"), "Config (*.json)")
        if path:
            self.panel.config().save(path)

    def open_runs_folder(self) -> None:
        import os

        runs_dir().mkdir(exist_ok=True)
        os.startfile(str(runs_dir()))  # noqa: S606

    def _ensure_experiment_window(self):
        from .experiment_window import ExperimentWindow

        if self._experiment_window is None:
            self._experiment_window = ExperimentWindow(self.panel.config, self.settings)
            self._experiment_window.set_base(self.panel.config(), "Current panel configuration")
        return self._experiment_window

    def open_experiment_window(self) -> None:
        w = self._ensure_experiment_window()
        w.show()
        w.raise_()
        w.activateWindow()

    def open_past_experiment(self) -> None:
        w = self._ensure_experiment_window()
        w.show()
        w.raise_()
        w.open_past()

    def reset_layout(self) -> None:
        self.hsplit.setSizes([340, max(900, self.width() - 340)])
        h = self.vsplit.height()
        self.vsplit.setSizes([int(h * 0.58), 52, int(h * 0.42)])

    def show_shortcuts(self) -> None:
        QMessageBox.information(self, "Shortcuts", SHORTCUTS_TEXT)

    def show_about(self) -> None:
        QMessageBox.about(self, "GA Rocket Lab",
                          "<b>GA Rocket Lab</b><br>A genetic algorithm evolving a NumPy neural network to land rockets "
                          "in Gymnasium LunarLander.<br>Course: Evolutionary Systems.")

    # ================================================================ persistence / closing
    def _restore_settings(self) -> None:
        s = self.settings
        g = s.value("geometry")
        if isinstance(g, QByteArray):
            self.restoreGeometry(g)
        for name, sp in (("hsplit", self.hsplit), ("vsplit", self.vsplit)):
            v = s.value(name)
            if isinstance(v, QByteArray):
                sp.restoreState(v)
        raw = s.value("config")
        if raw:
            try:
                self.panel.set_config(Config.from_dict(json.loads(raw)))
            except Exception as exc:
                self.status(f"Could not restore the last configuration ({exc}); using defaults")
        try:
            self.panel.restore_collapsed(json.loads(s.value("collapsed", "{}")))
        except Exception:
            pass
        self.panel.set_advanced(str(s.value("advanced", "false")).lower() == "true")
        try:
            i = int(s.value("speed", 0))
            self.speed_buttons[i].setChecked(True)
            self._on_speed(i)
        except Exception:
            self._on_speed(0)
        try:
            self.tabs.setCurrentIndex(int(s.value("tab", 0)))
        except Exception:
            pass
        if not isinstance(g, QByteArray):
            self.showMaximized()
        if not isinstance(s.value("vsplit"), QByteArray):
            QTimer.singleShot(0, self.reset_layout)

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("geometry", self.saveGeometry())
        s.setValue("hsplit", self.hsplit.saveState())
        s.setValue("vsplit", self.vsplit.saveState())
        s.setValue("collapsed", json.dumps(self.panel.collapsed_state()))
        cp = self.champ_panel
        s.setValue("champions_checked", json.dumps([str(c.path) for c in cp.checked_champions() if c.path]))
        s.setValue("champion_weather", json.dumps(cp.weather()))
        s.setValue("champ_new_terrain", cp.new_terrain.isChecked())
        s.setValue("champ_crowd", cp.crowd_check.isChecked())
        s.setValue("champ_crowd_n", cp.crowd_spin.value())
        s.setValue("config", self.panel.config().to_json() if self.state in (IDLE,) else self.run_cfg.to_json())

    def _wait_worker(self, timeout_ms: int = 120_000) -> None:
        w = self.worker
        waited = 0
        while w is not None and w.isRunning() and waited < timeout_ms:
            QApplication.processEvents()
            w.wait(50)
            waited += 50

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._experiment_window is not None and self._experiment_window.is_running():
            if QMessageBox.question(self, "Experiment", "Cancel the experiment?") != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._experiment_window.cancel()
        if self.state in (RUNNING, PAUSED) and self.worker is not None:
            box = QMessageBox(self)
            box.setWindowTitle("Close")
            box.setText("A run is in progress. Stop and save it before closing?")
            b_save = box.addButton("Stop && save", QMessageBox.ButtonRole.AcceptRole)
            b_disc = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is b_save:
                self.worker.stop()
            elif clicked is b_disc:
                self._discard_on_finish = True
                self.worker.stop()
                self.worker.cancel_final()
            else:
                event.ignore()
                return
            self.status("Saving the run…")
            self._wait_worker()
            self.on_thread_cleanup()
        elif self.state == FINISHING and self.worker is not None:
            self._wait_worker()
        self._stop_replay_worker()
        self._stop_champion_worker()
        if self._experiment_window is not None:
            self._experiment_window.close()
        if self._idle_problem is not None:
            self._idle_problem.close()
        self._save_settings()
        event.accept()

    def on_thread_cleanup(self) -> None:
        if self._discard_on_finish and self._last_folder:
            shutil.rmtree(self._last_folder, ignore_errors=True)


SHORTCUTS_TEXT = """Space — Start / Pause / Resume
N — Next generation (while paused)
Ctrl+. — Stop (final score)
Ctrl+R — Reset
1 / 2 / 3 / 4 — Speed 1× / 4× / 16× / Turbo
R — Replay best of the chosen generation
Esc — Exit replay
Ctrl+O / Ctrl+S — Load / Save config
Ctrl+E — Experiment window"""
