"""Main window: header, Settings drawer, scene / score / chart cards, Champion mode and Runs page (UI_SPEC §3-§7).

The state machine (SPEC 6.3), speeds, replay and parameter control behave exactly as before; only the presentation and
the placement of controls changed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QInputDialog, QMainWindow, QMessageBox, QScrollArea, QStackedWidget,
                               QVBoxLayout, QWidget, QFrame)

from ..champion import load_champions
from ..config import Config
from ..criteria import is_solved, needs_pad, pad_ok
from ..ga.engine import episode_seed
from ..ga.history import GenerationStats
from ..paths import champions_dir, presets_dir, runs_dir
from ..sim.snapshot import Snapshot
from . import theme
from .champion_panel import ChampionPanel
from .charts import DiversityChart, FitnessChart, LegendRow
from .control_panel import MODE_EDIT, MODE_LOCKED, MODE_TWEAK, ControlPanel
from .drawer import SettingsDrawer
from .network_view import NetworkView
from .runs_tab import RunsPage
from .score_card import ScoreCard
from .sim_view import (ROLE_BEST, ROLE_CHAMP0, ROLE_CROWD, ROLE_ELITE, SHOW_ALL, SHOW_BEST, SHOW_ELITES, SceneCard)
from .widgets import Card, CheckBox, Pills, Spin, Toasts, button, label, make_menu
from .worker import TURBO, ChampionWorker, ReplayWorker, TrainWorker

log = logging.getLogger(__name__)

IDLE, RUNNING, PAUSED, FINISHING, FINISHED, REPLAY = "idle", "running", "paused", "finishing", "finished", "replay"
SPEEDS = [("1×", 1.0, "1"), ("4×", 4.0, "2"), ("16×", 16.0, "3"), ("Turbo", TURBO, "4")]
SOLVED = 200.0
HEADER_H = 56


class ReplayDialog(QDialog):
    """Menu → Run → Replay generation…"""

    def __init__(self, parent: QWidget, n_gens: int, default: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("Replay generation")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.spin = Spin()
        self.spin.setRange(0, max(0, n_gens - 1))
        self.spin.setValue(default)
        self.val = CheckBox("box")
        self.val.setToolTip("Replay on a validation seed instead of the generation's own terrain.")
        form.addRow("Generation", self.spin)
        form.addRow("On the validation terrain", self.val)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Replay")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("GA Rocket Lab")
        self.resize(1600, 900)
        self.setMinimumSize(1280, 720)
        self.settings = QSettings(os.environ.get("GA_RLAB_SETTINGS_ORG", "GA Rocket Lab"), "GA Rocket Lab")

        self.state = IDLE
        self.mode = "train"  # train | champion | runs
        self.worker: TrainWorker | None = None
        self.replay_worker: ReplayWorker | None = None
        self.session = None
        self.run_cfg: Config = Config()  # config at Start
        self.cur_cfg: Config = Config()  # config with applied tweaks
        self.stats: list[GenerationStats] = []
        self.changes: list = []
        self.last_val = math.nan
        self.last_val_pad = math.nan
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
        self._replay_gen = 0
        self._tab_before_replay: int | None = None
        self.champ_worker: ChampionWorker | None = None
        self.champ_state = "stopped"  # stopped | running | paused
        self._train_best_genome = None
        self._isl_view = None
        self._champ_backup: dict | None = None
        self._champ_roles_n = 0
        self._champ_episode = 0
        self._details = False

        self._build_ui()
        self._build_menu()
        self._connect()
        self._restore_settings()
        self._load_champions()
        self._set_state(IDLE)
        self.drawer.set_open_immediately(True)  # open by default in Idle
        self.centralWidget().setFocus()
        QTimer.singleShot(150, self._refresh_idle_preview)

    # ================================================================ construction
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("Root")
        central.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # nothing shows a focus ring until the user tabs
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- header: app name + Menu | mode pills (centred) | actions of the current mode
        self.header = QWidget(central)
        self.header.setFixedHeight(HEADER_H)
        self.header.setObjectName("Root")
        self.h_left = QWidget(self.header)
        hl = QHBoxLayout(self.h_left)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(12)
        self.btn_menu = button("Menu", "menu", small=True)
        hl.addWidget(self.btn_menu)
        self.btn_settings = button("Settings", "menu", small=True, tip="Ctrl+,")  # Train mode only (see _set_header_page)
        hl.addWidget(self.btn_settings)
        self.mode_pills = Pills(["Train", "Champion", "Runs"])
        self.mode_pills.setParent(self.header)
        self.btn_train, self.btn_champion, self.btn_runs = self.mode_pills.buttons
        self.h_right = QStackedWidget(self.header)

        # train actions
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(6)
        self.speed_pills = Pills([s[0] for s in SPEEDS], small=True,
                                 tips=[f"Simulation speed (key {s[2]})" + (": no drawing, fastest training" if s[1] == TURBO else "")
                                       for s in SPEEDS])
        self.speed_buttons = self.speed_pills.buttons
        self.btn_next = button("Next", "ghost", tip="Run exactly one generation, then pause (N)")
        self.btn_stop = button("Stop", tip="Stop and compute the final score (Ctrl+.)")
        self.btn_primary = button("Start", "primary", tip="Space")
        for x in (self.speed_pills, self.btn_next, self.btn_stop, self.btn_primary):
            l.addWidget(x)
        self.h_right.addWidget(w)
        # champion actions
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(6)
        self.btn_new_terrain = button("New terrain", "ghost", tip="End this landing and start a new one with the current weather")
        self.champ_speed_pills = Pills([s[0] for s in SPEEDS[:3]], small=True)
        self.champ_speed_buttons = self.champ_speed_pills.buttons
        self.btn_champ_primary = button("Pause", "primary", tip="Space")
        for x in (self.btn_new_terrain, self.champ_speed_pills, self.btn_champ_primary):
            l.addWidget(x)
        self.h_right.addWidget(w)
        # runs actions
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        self.btn_open_folder = button("Open folder", "ghost")
        l.addWidget(self.btn_open_folder)
        self.h_right.addWidget(w)
        outer.addWidget(self.header)

        # ---- body
        self.body = QStackedWidget()
        outer.addWidget(self.body, 1)

        scene_page = QWidget()
        scene_page.setObjectName("Page")
        sp = QHBoxLayout(scene_page)
        sp.setContentsMargins(20, 0, 20, 20)
        sp.setSpacing(16)
        self.scene = SceneCard()
        self.sim = self.scene.sim
        sp.addWidget(self.scene, 1)

        self.side_stack = QStackedWidget()
        self.side_stack.setFixedWidth(400)
        # train side: score card + chart card
        train_side = QWidget()
        tl = QVBoxLayout(train_side)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(16)
        self.score = ScoreCard()
        tl.addWidget(self.score)
        self.chart_card = Card()
        self.chart_card.setMinimumHeight(240)
        cl = QVBoxLayout(self.chart_card)
        cl.setContentsMargins(8, 16, 8, 8)
        cl.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(12, 0, 12, 0)
        self.chart_pills = Pills(["Progress", "Diversity", "Network"], small=True)
        head.addWidget(self.chart_pills)
        head.addStretch()
        cl.addLayout(head)
        cl.addSpacing(8)
        self.legend = LegendRow()
        cl.addWidget(self.legend)
        self.caption = label("", "caption")
        self.caption.setContentsMargins(12, 0, 12, 0)
        self.caption.setFixedHeight(22)
        cl.addWidget(self.caption)
        self.chart_stack = QStackedWidget()
        self.fitness = FitnessChart()
        self.diversity = DiversityChart()
        self.network = NetworkView()
        for wdg in (self.fitness, self.diversity, self.network):
            self.chart_stack.addWidget(wdg)
        cl.addWidget(self.chart_stack, 1)
        self.hint = label("Click the chart to replay that generation", "hint")
        self.hint.setContentsMargins(12, 2, 12, 4)
        cl.addWidget(self.hint)
        tl.addWidget(self.chart_card, 1)
        self.side_stack.addWidget(train_side)
        # champion side
        self.champ_panel = ChampionPanel()
        champ_scroll = QScrollArea()
        champ_scroll.setWidgetResizable(True)
        champ_scroll.setFrameShape(QFrame.Shape.NoFrame)
        champ_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        champ_scroll.setWidget(self.champ_panel)
        self.champ_panel.setObjectName("Page")
        self.side_stack.addWidget(champ_scroll)
        sp.addWidget(self.side_stack)
        self.body.addWidget(scene_page)

        self.runs_tab = RunsPage()
        self.body.addWidget(self.runs_tab)

        # ---- overlays
        self.panel = ControlPanel()
        self.drawer = SettingsDrawer(central, self.panel)
        self.toasts = Toasts(central, lambda: self.scene.result.height() + 36 if self.scene.result.isVisible() else 0)
        self.drawer.raise_()
        self.legend.set_items([("Best", theme.FLARE, False), ("Average", theme.INK_4, False), ("Solved", theme.GOOD, True)])
        self.caption.hide()

    def _menu_action(self, menu, text, slot, shortcut="", checkable=False) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        a.setCheckable(checkable)
        if checkable:
            a.toggled.connect(slot)
        else:
            a.triggered.connect(slot)
        menu.addAction(a)
        self.addAction(a)  # shortcuts must work while the menu is closed
        return a

    def _submenu(self, parent, title: str):
        m = make_menu(parent)
        m.setTitle(title)
        parent.addMenu(m)
        return m

    def _build_menu(self) -> None:
        self.menu = make_menu(self)
        m = self._submenu(self.menu, "File")
        self.act_load = self._menu_action(m, "Load config…", self.load_config_file, "Ctrl+O")
        self.act_save = self._menu_action(m, "Save config as…", self.save_config_file, "Ctrl+S")
        self._menu_action(m, "Open runs folder", self.open_runs_folder)
        m.addSeparator()
        self._menu_action(m, "Exit", self.close)

        m = self._submenu(self.menu, "Run")
        self.act_start = self._menu_action(m, "Start", self.on_start)
        self.act_pause = self._menu_action(m, "Pause / Resume", self.on_pause_toggle)
        self.act_space = self._menu_action(m, "Start / Pause / Resume", self.on_space, "Space")
        self.act_next = self._menu_action(m, "Next generation", self.on_next, "N")
        self.act_stop = self._menu_action(m, "Stop", self.on_stop, "Ctrl+.")
        self.act_reset = self._menu_action(m, "Reset", self.on_reset, "Ctrl+R")
        m.addSeparator()
        self.act_replay = self._menu_action(m, "Replay best", self.on_replay_last, "R")
        self.act_replay_dialog = self._menu_action(m, "Replay generation…", self.replay_dialog)
        self.act_exit_replay = self._menu_action(m, "Exit replay", self.on_exit_replay)
        m.addSeparator()
        self.speed_actions = []
        for i, (txt, _val, key) in enumerate(SPEEDS):
            self.speed_actions.append(self._menu_action(m, f"Speed {txt}", lambda _=False, i=i: self.speed_buttons[i].click(), key))

        m = self._submenu(self.menu, "View")
        grp = QActionGroup(self)
        self.show_actions = {}
        for text, key in (("Show all", SHOW_ALL), ("Elites only", SHOW_ELITES), ("Best only", SHOW_BEST)):
            a = self._menu_action(m, text, lambda on, k=key: on and self.sim.set_filter(k), checkable=True)
            grp.addAction(a)
            self.show_actions[key] = a
        self.show_actions[SHOW_ALL].setChecked(True)
        m.addSeparator()
        self.act_details = self._menu_action(m, "Chart details", self.set_chart_details, checkable=True)
        self.act_last_result = self._menu_action(m, "Show last result", self.show_last_result)
        self.act_settings = self._menu_action(m, "Settings", self.toggle_settings, "Ctrl+,")

        m = self._submenu(self.menu, "Experiment")
        self._menu_action(m, "Open experiment window…", self.open_experiment_window, "Ctrl+E")
        self._menu_action(m, "Open past experiment…", self.open_past_experiment)

        m = self._submenu(self.menu, "Help")
        self._menu_action(m, "Shortcuts", self.show_shortcuts)
        self._menu_action(m, "About", self.show_about)

        self.esc = QShortcut(QKeySequence("Esc"), self)
        self.esc.setContext(Qt.ShortcutContext.WindowShortcut)
        self.esc.activated.connect(self.on_escape)

    def _connect(self) -> None:
        self.btn_menu.clicked.connect(lambda: self.menu.popup(self.btn_menu.mapToGlobal(self.btn_menu.rect().bottomLeft())))
        self.btn_settings.clicked.connect(self.toggle_settings)
        self.btn_primary.clicked.connect(self.on_primary)
        self.btn_champ_primary.clicked.connect(self.on_primary)
        self.btn_next.clicked.connect(self.on_next)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_new_terrain.clicked.connect(lambda: self.champ_panel.btn_apply.click())
        self.btn_open_folder.clicked.connect(self.open_runs_folder)
        self.scene.save_champion.connect(self.save_run_as_champion)
        self.scene.new_run.connect(self.on_primary)
        self.scene.replay_again.connect(lambda: self.on_replay(self._replay_gen, self._replay_val_flag))
        self.scene.replay_done.connect(self.on_exit_replay)
        self.speed_pills.selected.connect(self._on_speed)
        self.champ_speed_pills.selected.connect(self._on_speed)
        self.mode_pills.selected.connect(self._on_mode)
        self.chart_pills.selected.connect(self._on_chart_tab)
        self.fitness.gen_clicked.connect(lambda g: self.on_replay(g))
        self.panel.config_edited.connect(self._on_panel_edited)
        self.panel.request_preset.connect(self.load_preset)
        self.panel.request_defaults.connect(lambda: self.panel.set_config(Config()))
        self.panel.request_save.connect(self.save_config_file)
        self.panel.request_load.connect(self.load_config_file)
        self.panel.advanced_changed.connect(lambda on: self.settings.setValue("advanced", on))
        self.runs_tab.load_config_requested.connect(self._use_run_settings)
        self.runs_tab.message.connect(lambda t, e: self.toasts.show(t, e))
        self.runs_tab.can_load_config = lambda: self.state == IDLE
        cp = self.champ_panel
        cp.selection_changed.connect(self._on_champ_selection)
        cp.new_terrain_changed.connect(lambda _: self._restart_champion())
        cp.weather_changed.connect(lambda w: self.champ_worker and self.champ_worker.set_weather(w))
        cp.apply_now.connect(lambda: self.champ_worker and self.champ_worker.apply_now())
        cp.counters_reset.connect(self._update_champion_hud)
        cp.request_add_best.connect(self._add_best_champion)
        cp.message.connect(lambda t, e: self.toasts.show(t, e))
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._refresh_idle_preview)

    # ================================================================ layout
    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._layout_header()
        self.drawer.reposition()
        self.toasts.reposition()
        self.side_stack.setFixedWidth(400 if self.width() >= 1500 else 360)
        self.score.set_compact(self.height() < 820)

    def _layout_header(self) -> None:
        w = self.header.width()
        h = self.header.height()
        lw = self.h_left.sizeHint()
        self.h_left.setGeometry(20, (h - lw.height()) // 2, lw.width(), lw.height())
        cw = self.mode_pills.sizeHint()
        self.mode_pills.setGeometry((w - cw.width()) // 2, (h - cw.height()) // 2, cw.width(), cw.height())
        rs = self.h_right.currentWidget().sizeHint()
        self.h_right.setGeometry(w - 20 - rs.width(), (h - rs.height()) // 2, rs.width(), rs.height())

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._layout_header()

    # ================================================================ state machine
    def _set_state(self, st: str) -> None:
        self.state = st
        s = st
        run_or_pause = s in (RUNNING, PAUSED)
        self.btn_primary.setText({IDLE: "Start", RUNNING: "Pause", PAUSED: "Resume", FINISHING: "Pause", FINISHED: "New run",
                                  REPLAY: "Resume" if self._prev_state == PAUSED else "New run"}[s])
        theme_ok = s == IDLE and not self.panel.errors()
        self.btn_primary.setEnabled({IDLE: theme_ok, RUNNING: True, PAUSED: True, FINISHING: False, FINISHED: True,
                                     REPLAY: False}[s])
        errs = self.panel.errors() if s == IDLE else []
        self.btn_primary.setToolTip(f"Fix this first: {errs[0]}" if errs else "Space")
        self.btn_next.setEnabled(s == PAUSED)
        self.btn_stop.setEnabled(run_or_pause or s == FINISHING)
        self.btn_stop.setText("Cancel" if s == FINISHING else "Stop")
        self.btn_stop.setToolTip("Skip the final score" if s == FINISHING else "Stop and compute the final score (Ctrl+.)")
        idle_like = s in (IDLE, PAUSED, FINISHED)
        for b in (self.btn_champion, self.btn_runs):
            b.setEnabled(idle_like)
            b.setToolTip("" if idle_like else "Pause training first")
        for b in self.speed_buttons[:3]:
            b.setEnabled(s != FINISHING)
        self.speed_buttons[3].setEnabled(s != FINISHING and self.mode != "champion")
        self.act_start.setEnabled(s == IDLE)
        self.act_pause.setEnabled(run_or_pause)
        self.act_next.setEnabled(s == PAUSED)
        self.act_stop.setEnabled(run_or_pause or s == FINISHING)
        self.act_reset.setEnabled(s in (PAUSED, FINISHED))
        can_replay = s in (PAUSED, FINISHED, REPLAY) and len(self.stats) > 0 and self.mode == "train"
        self.act_replay.setEnabled(can_replay)
        self.act_replay_dialog.setEnabled(can_replay)
        self.act_exit_replay.setEnabled(s == REPLAY)
        self.act_load.setEnabled(s == IDLE)
        self.act_last_result.setEnabled(s == FINISHED)
        self.panel.mode_note = "training" if s != FINISHED else "finished"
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
            self._update_scene_overlays()
        chart_click = s in (PAUSED, FINISHED, REPLAY) and self.mode == "train"
        self.fitness.set_clickable(chart_click)
        self._update_hint()
        self._layout_header()
        self.runs_tab._update_detail()

    def _update_hint(self) -> None:
        self.hint.setVisible(self.chart_pills.index() == 0 and self.fitness.clickable)

    def _update_scene_overlays(self) -> None:
        """HUD, veil, result card and replay pill for the current Train state."""
        if self.mode != "train":
            return
        s = self.state
        sim = self.sim
        sim.set_veil(None)
        if s == IDLE:
            sim.set_hud(None)
        elif s == RUNNING and self.speed == TURBO and self.worker is not None:
            sim.set_veil("Turbo", "Drawing is paused. Charts keep updating.")
            self._train_hud()
        elif s == FINISHING:
            sim.set_veil("Final score", f"Evaluating on {self.run_cfg.evaluation.final_episodes} new terrains…")
            sim.set_hud(None)
        elif s == FINISHED:
            if self.scene.result.isVisible():
                sim.set_hud(None)
            else:
                self._train_hud()
        elif s == REPLAY:
            sim.set_hud(None)
        else:
            self._train_hud()
        if s != FINISHED:
            self.scene.hide_result()
        if s != REPLAY:
            self.scene.hide_replay()

    def _train_hud(self) -> None:
        self.sim.set_hud([("Generation ", False), (str(self.sim.gen + 1), True), (" of ", False), (str(self.sim.max_gen), True)])

    def toast(self, text: str, error: bool = False) -> None:
        self.toasts.show(text, error)

    def status(self, text: str) -> None:
        log.info("%s", text)

    # ================================================================ drawer
    def toggle_settings(self) -> None:
        if self.mode != "train":
            return
        if self.drawer.is_open:
            self.drawer.close_drawer()
        else:
            self.drawer.open_drawer()

    def on_escape(self) -> None:
        if self.drawer.is_open:
            self.drawer.close_drawer()
        elif self.state == REPLAY:
            self.on_exit_replay()
        elif self.scene.result.isVisible():
            self.scene.hide_result()
            self._update_scene_overlays()

    def set_chart_details(self, on: bool) -> None:
        self._details = on
        self.fitness.set_details(on)
        self.diversity.set_details(on)

    # ================================================================ actions
    def _on_panel_edited(self) -> None:
        self.settings.setValue("config", self.panel.config().to_json())
        if self.state == IDLE:
            self._set_state(IDLE)
            self._idle_timer.start(500)

    def on_primary(self) -> None:
        if self.mode == "champion":
            self.on_space()
            return
        if self.state == FINISHED:
            self.on_reset()
        else:
            self.on_space()

    def on_start(self) -> None:
        if self.mode == "champion":
            if self.champ_state == "stopped":
                self._restart_champion()
            return
        if self.state != IDLE:
            return
        errs = self.panel.errors()
        if errs:
            self.toast("Fix the settings first: " + errs[0], True)
            return
        cfg = self.panel.config()
        self.run_cfg = self.cur_cfg = cfg
        self.settings.setValue("config", cfg.to_json())
        self.stats, self.changes, self.last_val, self.last_val_pad = [], [], math.nan, math.nan
        self.fitness.clear()
        self.diversity.set_stats([])
        self.score.reset("Starting…")
        self.sim.clear()
        self.sim.fade_enabled = True
        self.sim.max_gen = cfg.max_generations
        self.sim.gen = 0
        self.drawer.close_drawer()
        w = TrainWorker(cfg, self.speed)
        self.worker = w
        w.frame.connect(self._on_train_frame)
        w.islands_started.connect(self._on_islands_started)
        w.generation_started.connect(self._on_gen_started)
        w.generation_done.connect(self._on_gen_done)
        w.change_applied.connect(self._on_change_applied)
        w.run_finished.connect(self._on_run_finished)
        w.session_ready.connect(self._on_session_ready)
        w.error.connect(self._on_worker_error)
        w.state_changed.connect(self._on_worker_state)
        w.finished.connect(self._on_thread_finished)
        self._set_state(RUNNING)
        w.start()

    def on_space(self) -> None:
        """Space: Start in Idle (or stopped Champion mode), otherwise pause / resume; New run when finished."""
        if self.mode == "champion":
            (self.on_start if self.champ_state == "stopped" else self.on_pause_toggle)()
        elif self.mode != "train":
            return
        elif self.state == IDLE:
            self.on_start()
        elif self.state in (RUNNING, PAUSED):
            self.on_pause_toggle()
        elif self.state == FINISHED:
            self.on_reset()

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
        elif self.state == PAUSED and self.worker:
            if not self._apply_tweaks():
                return
            self.drawer.close_drawer()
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
            self.toast("Fix the settings first: " + errs[0], True)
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
            return
        if self.state == FINISHING and self.worker:
            self.worker.cancel_final()
            return
        if self.state in (RUNNING, PAUSED) and self.worker:
            self.worker.stop()
            self._set_state(FINISHING)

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

    def _go_idle(self) -> None:
        self.worker = None
        self.session = None
        self.stats, self.changes, self.last_val, self.last_val_pad = [], [], math.nan, math.nan
        self.fitness.clear()
        self.diversity.set_stats([])
        self.score.reset()
        self.runs_tab.clear_live()
        self.sim.clear()
        self.scene.hide_result()
        self._set_state(IDLE)
        self._idle_key = None
        self._refresh_idle_preview()
        if self.mode == "train":
            self.drawer.open_drawer()

    # ---- speed
    def _on_speed(self, i: int) -> None:
        if self.mode == "champion" and SPEEDS[i][1] == TURBO:
            return
        self.speed = SPEEDS[i][1]
        self.settings.setValue("speed", i)
        self.speed_pills.set_index(i)
        self.champ_speed_pills.set_index(min(i, 2))
        if self.worker is not None:
            self.worker.set_speed(self.speed)
        if self.replay_worker is not None:
            self.replay_worker.set_speed(self.speed)
        if self.champ_worker is not None:
            self.champ_worker.set_speed(self.speed)
        self._update_scene_overlays()
        self.sim.request_repaint()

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
            self._set_state(PAUSED)  # e.g. after "Next" the worker pauses itself

    def _on_islands_started(self, ids, roles) -> None:
        """Island model: roles and island tint of the individuals about to be drawn (arrives just before generation_started)."""
        self._isl_view = (np.asarray(ids), np.asarray(roles))

    def _on_gen_started(self, gen: int, n_elite: int, best) -> None:
        p = self.run_cfg.population_size
        roles = np.full(p, ROLE_CROWD, dtype=np.int64)
        if n_elite > 0 and best is not None:
            roles[0] = ROLE_BEST
            roles[1:n_elite] = ROLE_ELITE
        isl, self._isl_view = self._isl_view, None
        if isl is not None:  # roles ROLE_CROWD / ROLE_ELITE / ROLE_BEST are 0 / 1 / 2, the same codes the engine reports
            self.sim.set_roles(isl[1])
            self.sim.set_islands(isl[0] if self.run_cfg.n_islands > 1 else None)
        else:
            self.sim.set_roles(roles)
        self.sim.gen = gen
        self.sim.max_gen = self.cur_cfg.max_generations
        self._train_best_genome = best
        self._show_train_network()
        if self.state in (RUNNING, PAUSED) and self.mode == "train":
            self._update_scene_overlays()

    def _on_gen_done(self, s: GenerationStats) -> None:
        self.stats.append(s)
        if not math.isnan(s.val_score):
            self.last_val = s.val_score
            self.last_val_pad = s.val_on_pad
        self.fitness.set_stats(self.stats)
        self.diversity.set_stats(self.stats)
        if self.chart_pills.index() == 0:
            self._sync_caption()
        if self.state != REPLAY:
            self.score.set_criterion(self.cur_cfg)
            self.score.show_stats(s, self.last_val, self.cur_cfg.max_generations, self.last_val_pad)
        self.runs_tab.update_live(len(self.stats), s.best_ever, s.wall_time_s, bool(self.changes))
        if self.state == PAUSED:
            self._set_state(PAUSED)

    def _on_change_applied(self, ch) -> None:
        self.changes.append(ch)
        self.fitness.set_changes(self.changes)

    def _on_run_finished(self, history, folder) -> None:
        self._last_folder = folder
        if self.state != FINISHED:
            self._set_state(FINISHED)
        self.runs_tab.clear_live()
        self.runs_tab.reload()
        self._show_result_card()
        if folder:
            self.toast("Run saved")

    def _solved_generation(self) -> int | None:
        for s in self.stats:
            if not math.isnan(s.val_score) and is_solved(self.run_cfg, s.val_score, s.val_on_pad, SOLVED):
                return s.gen
        return None

    def _show_result_card(self) -> None:
        h = self.session.history if self.session else None
        score = h.final_score if h is not None else None
        solved = bool(h.solved) if h is not None and h.solved is not None else False
        n = self.run_cfg.evaluation.final_episodes
        sub = f"Averaged over {n} new terrains"
        rate = h.final_on_pad_rate if h is not None else None
        if needs_pad(self.run_cfg) and rate is not None:
            sub += f" · {round(100 * rate)}% on pad"
        if score is None:
            text, sub = f"Stopped at generation {len(self.stats)}", "No final score was computed"
        elif solved:
            g = self._solved_generation()
            text = f"Solved at generation {g}" if g is not None else "Solved"
        elif h is not None and h.status == "stopped":
            text = f"Stopped at generation {len(self.stats)}"
        elif score >= SOLVED and needs_pad(self.run_cfg) and not pad_ok(self.run_cfg, rate):
            text = "Not solved"
            sub = f"Not solved — only {round(100 * (rate or 0))}% on pad"
        else:
            text = "Not solved"
        self.scene.show_result(score, solved, text, sub)
        self.sim.set_hud(None)

    def show_last_result(self) -> None:
        if self.state == FINISHED and self.session is not None:
            self._show_result_card()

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
        self.toast(msg, True)

    def save_run_as_champion(self) -> None:
        if self.session is None:
            return
        c = self.session.best_champion()
        if c is None:
            self.toast("This run has no validated individual to save.", True)
            return
        name, ok = QInputDialog.getText(self, "Save as champion", "Champion name:", text=c.name)
        if not ok or not name.strip():
            return
        c.name = name.strip()
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", c.name)
        try:
            c.save(champions_dir() / f"{slug}.json")
        except OSError as exc:
            self.toast(f"Could not save the champion: {exc}", True)
            return
        self.champ_panel.add_champion(c, checked=False)
        self.toast("Saved as champion")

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
            self._update_scene_overlays()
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
            self._update_scene_overlays()
        except Exception as exc:  # preview is cosmetic; never block the UI on it
            log.warning("idle preview failed: %s", exc)

    # ================================================================ replay
    _replay_val_flag = False

    def _genome_for_gen(self, gen: int):
        if self.session is None:
            return None
        hof = self.session.history.hall_of_fame
        return hof[gen] if 0 <= gen < len(hof) else None

    def on_replay_last(self) -> None:
        if self.stats:
            self.on_replay(len(self.stats) - 1)

    def replay_dialog(self) -> None:
        if not self.stats or self.state not in (PAUSED, FINISHED, REPLAY):
            return
        dlg = ReplayDialog(self, len(self.stats), self._replay_gen if self._replay_gen < len(self.stats) else len(self.stats) - 1)
        if dlg.exec():
            self.on_replay(dlg.spin.value(), dlg.val.isChecked())

    def on_replay(self, gen: int | None = None, validation: bool = False) -> None:
        if self.mode != "train" or self.state not in (PAUSED, FINISHED, REPLAY):
            return
        if gen is None:
            gen = len(self.stats) - 1
        genome = self._genome_for_gen(gen)
        if genome is None or not 0 <= gen < len(self.stats):
            return
        if self.state != REPLAY:
            self._prev_state = self.state
            self._sim_backup = dict(snap=self.sim.snap, terrain=self.sim.terrain, roles=self.sim.roles.copy(),
                                    gen=self.sim.gen, fade=self.sim.fade_enabled, filter=self.sim.filter)
        self._stop_replay_worker()
        cfg = self.run_cfg
        seed = 1_000_000 if validation else episode_seed(cfg.seed, 0 if cfg.evaluation.seed_policy == "fixed" else gen, 0)
        self._replay_gen = gen
        self._replay_val_flag = validation
        self.drawer.close_drawer()
        self.scene.hide_result()
        self.sim.clear()
        self.sim.fade_enabled = False
        self.sim.set_filter(SHOW_ALL)
        self.sim.set_roles(np.array([ROLE_BEST]))
        self.sim.gen = gen
        self.sim.set_hud(None)
        self.sim.set_veil(None)
        self.scene.show_replay(gen, self.stats[gen].best)
        self.network.set_network(cfg.network.hidden, cfg.network.activation, genome)
        self._sync_caption()
        self.score.set_criterion(self.cur_cfg)
        self.score.show_individual(self.stats[gen], self.cur_cfg.max_generations, self.last_val, self.last_val_pad)
        w = ReplayWorker(cfg, genome, seed, self.speed)
        self.replay_worker = w
        w.frame.connect(self._on_replay_frame)
        w.error.connect(self._on_worker_error)
        self._set_state(REPLAY)
        w.start()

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
        self.scene.hide_replay()
        if self.stats:
            self.score.set_criterion(self.cur_cfg)
            self.score.show_stats(self.stats[-1], self.last_val, self.cur_cfg.max_generations, self.last_val_pad)
        self._set_state(self._prev_state)
        if self._prev_state == FINISHED:
            self.sim.set_hud(None)
            self._show_result_card()

    # ================================================================ champions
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
        if warns:
            log.warning("champions: %s", "; ".join(warns))

    # ================================================================ mode switching
    def _on_mode(self, i: int) -> None:
        target = ("train", "champion", "runs")[i]
        if target == self.mode:
            return
        if target != "train" and self.state not in (IDLE, PAUSED, FINISHED):
            self.mode_pills.set_index(("train", "champion", "runs").index(self.mode))
            return
        if self.mode == "champion":
            self._leave_champion_mode()  # back to Train internally
        self.settings.setValue("mode", target)
        if target == "champion":
            self._enter_champion_mode()
        elif target == "runs":
            self.mode = "runs"
            self.drawer.set_open_immediately(False)
            self.body.setCurrentIndex(1)
            self.h_right.setCurrentIndex(2)
            self.btn_settings.setVisible(False)
            self.runs_tab.reload()
            if not self.runs_tab._selected_row():
                self.runs_tab.select_first()
        else:
            self.mode = "train"
            self.body.setCurrentIndex(0)
            self.side_stack.setCurrentIndex(0)
            self.h_right.setCurrentIndex(0)
            self.btn_settings.setVisible(True)
            if self.state == IDLE:
                self.drawer.open_drawer()
            self._idle_key = None
            self._refresh_idle_preview()
            self._set_state(self.state)
        self._layout_header()

    def _use_run_settings(self, cfg: Config) -> None:
        self.panel.set_config(cfg)
        self.mode_pills.set_index(0)
        self._on_mode(0)
        self.drawer.open_drawer()

    def _enter_champion_mode(self) -> None:
        self._idle_timer.stop()
        self.drawer.set_open_immediately(False)
        self._champ_backup = dict(snap=self.sim.snap, terrain=self.sim.terrain, roles=self.sim.roles.copy(),
                                  gen=self.sim.gen, fade=self.sim.fade_enabled)
        self.mode = "champion"
        self.body.setCurrentIndex(0)
        self.side_stack.setCurrentIndex(1)
        self.h_right.setCurrentIndex(1)
        self.btn_settings.setVisible(False)
        if self.speed == TURBO:
            self.speed_buttons[2].click()
        self.speed_buttons[3].setEnabled(False)
        self.sim.fade_enabled = False
        self.sim.crowd_scale = 0.45
        self.sim.clear()
        self.sim.set_hud(None)
        self.sim.set_veil(None)
        self.scene.hide_result()
        self.scene.hide_replay()
        self.champ_panel.set_episode(0)
        self._restart_champion()

    def _leave_champion_mode(self) -> None:
        self._stop_champion_worker()
        self.champ_state = "stopped"
        self.mode = "train"
        b = self._champ_backup or {}
        self.sim.crowd_scale = 1.0
        self.sim.clear()
        self.sim.fade_enabled = b.get("fade", True)
        if b.get("terrain") is not None:
            self.sim.terrain = b["terrain"]
        self.sim.set_roles(b.get("roles", np.zeros(0, dtype=np.int64)))
        self.sim.gen = b.get("gen", 0)
        if b.get("snap") is not None:
            self.sim.snap = b["snap"]
        self.sim.champ_colors = list(theme.SERIES)
        self.sim.request_repaint()
        self._show_train_network()
        self.speed_buttons[3].setEnabled(True)
        self._set_state(self.state)
        if self.state == FINISHED and self.session is not None:
            self._show_result_card()

    def _stop_champion_worker(self) -> None:
        w = self.champ_worker
        if w is not None:
            w.stop()
            w.wait(5000)
            w.deleteLater()
            self.champ_worker = None

    def _on_champ_selection(self) -> None:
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
            self.sim.set_hud(None)
            self.sim.set_veil("Tick at least one champion", "Use Add to bring one in.")
            self._champion_transport()
            return
        self.sim.set_veil(None)
        self.sim.clear()
        self.champ_panel.results.clear()
        self.champ_panel.refresh_results()
        crowd = self.champ_panel.crowd_count()
        k = len(champs)
        roles = np.full(k + crowd, ROLE_CROWD, dtype=np.int64)
        roles[:k] = [ROLE_CHAMP0 + i for i in range(k)]
        self.sim.champ_colors = list(theme.SERIES)
        self.sim.set_roles(roles)
        self.sim.set_filter(SHOW_ALL)
        w = ChampionWorker(champs, self.champ_panel.weather(), self.champ_panel.new_terrain.isChecked(), crowd, self.speed)
        self.champ_worker = w
        self.champ_state = "running"
        w.frame.connect(self._on_champion_frame)
        w.episode_started.connect(self._on_episode_started)
        w.episode_result.connect(self._on_episode_result)
        w.error.connect(self._on_worker_error)
        self._champion_transport()
        self._update_champion_hud()
        w.start()

    def _champion_transport(self) -> None:
        st = self.champ_state
        self.btn_champ_primary.setText({"stopped": "Start", "running": "Pause", "paused": "Resume"}[st])
        self.btn_champ_primary.setEnabled(st in ("running", "paused") or bool(self.champ_panel.checked_indices()))
        self.btn_new_terrain.setEnabled(st in ("running", "paused"))
        self.btn_champion.setEnabled(True)
        self.btn_runs.setEnabled(True)
        self.btn_champion.setToolTip("")
        self.btn_runs.setToolTip("")
        self.act_start.setEnabled(st == "stopped")
        self.act_pause.setEnabled(st in ("running", "paused"))
        self.act_next.setEnabled(False)
        self.act_stop.setEnabled(st in ("running", "paused"))
        self.act_reset.setEnabled(False)
        self.act_replay.setEnabled(False)
        self.act_replay_dialog.setEnabled(False)
        self.act_exit_replay.setEnabled(False)
        self.act_last_result.setEnabled(False)
        self._layout_header()

    def _on_champion_frame(self, snap: Snapshot) -> None:
        if self.mode != "champion" or self.sender() is not self.champ_worker:
            return  # a late frame from a worker that was already stopped
        self.sim.set_snapshot(snap)

    def _on_episode_started(self, n: int, weather_changed: bool) -> None:
        self._champ_episode = n
        self.champ_panel.set_episode(n)
        self.champ_panel.mark_weather_applied(weather_changed)
        self._update_champion_hud()

    def _on_episode_result(self, res) -> None:
        self.champ_panel.add_results(res)

    def _update_champion_hud(self) -> None:
        if self.mode != "champion":
            return
        w = self.champ_panel._applied_weather or self.champ_panel.weather()
        parts = [("Landing ", False), (str(self._champ_episode), True)]
        parts += [(" · wind ", False), (f"{w['wind_power']:.1f}", True)] if w.get("enable_wind") else [(" · calm", False)]
        self.sim.set_hud(parts)

    def _add_best_champion(self) -> None:
        if self.session is None:
            self.toast("Train something first, then pause it or let it finish.")
            return
        c = self.session.best_champion()
        if c is None:
            self.toast("The current run has no validated individual yet.")
            return
        self.champ_panel.add_champion(c)

    # ---- network view and chart tabs
    def _on_chart_tab(self, i: int) -> None:
        self.chart_stack.setCurrentIndex(i)
        self.settings.setValue("tab", i)
        self._sync_caption()
        self._update_hint()

    def _sync_caption(self) -> None:
        i = self.chart_pills.index()
        if i == 0:
            items = [("Best", theme.FLARE, False), ("Average", theme.INK_4, False), ("Solved", theme.GOOD, True)]
            if self.fitness.n_islands > 1:  # thin lines: the best of every island
                items.insert(2, (f"{self.fitness.n_islands} islands", theme.ISLANDS[0], False))
            self.legend.set_items(items)
            self.legend.show()
            self.caption.hide()
        elif i == 1:
            self.legend.set_items([("Gene diversity", theme.INK_2, False)])
            self.legend.show()
            self.caption.hide()
        else:
            self.legend.hide()
            self.caption.setText(self.network.caption)
            self.caption.show()

    def _network_visible(self) -> bool:
        return self.chart_stack.currentWidget() is self.network

    def _show_train_network(self) -> None:
        cfg = self.run_cfg if self.state != IDLE else self.panel.config()
        g = self._train_best_genome
        if g is not None:
            self.network.set_network(cfg.network.hidden, cfg.network.activation, g)
        else:
            self.network.set_network(cfg.network.hidden, cfg.network.activation, None)
        self._sync_caption()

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

    # ================================================================ misc UI actions
    def load_preset(self, path: str) -> None:
        try:
            self.panel.set_config(Config.load(path))
        except Exception as exc:
            self.toast(f"Could not load {path}: {exc}", True)

    def load_config_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load config", str(presets_dir()), "Config (*.json)")
        if path:
            self.load_preset(path)

    def save_config_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save config", str(presets_dir() / "my_config.json"), "Config (*.json)")
        if path:
            self.panel.config().save(path)
            self.toast("Settings saved")

    def open_runs_folder(self) -> None:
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
        raw = s.value("config")
        if raw:
            try:
                self.panel.set_config(Config.from_dict(json.loads(raw)))
            except Exception as exc:
                log.warning("could not restore the last configuration (%s); using defaults", exc)
        try:
            self.panel.restore_collapsed(json.loads(s.value("collapsed", "{}")))
        except Exception:
            pass
        self.panel.set_advanced(str(s.value("advanced", "false")).lower() == "true")
        try:
            self._on_speed(int(s.value("speed", 0)))
        except Exception:
            self._on_speed(0)
        try:
            i = int(s.value("tab", 0))
            self.chart_pills.set_index(i)
            self._on_chart_tab(i)
        except Exception:
            pass
        if not isinstance(g, QByteArray):
            self.showMaximized()

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("geometry", self.saveGeometry())
        s.setValue("collapsed", json.dumps(self.panel.collapsed_state()))
        cp = self.champ_panel
        s.setValue("champions_checked", json.dumps([str(c.path) for c in cp.checked_champions() if c.path]))
        s.setValue("champion_weather", json.dumps(cp.weather()))
        s.setValue("champ_new_terrain", cp.new_terrain.isChecked())
        s.setValue("champ_crowd", cp.crowd_check.isChecked())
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


SHORTCUTS_TEXT = """Space — Start / Pause / Resume (New run when finished)
N — Next generation (while paused)
Ctrl+. — Stop (final score)
Ctrl+R — Reset
1 / 2 / 3 / 4 — Speed 1× / 4× / 16× / Turbo
R — Replay the best of the last generation
Esc — Close settings / exit replay / dismiss the result card
Ctrl+, — Settings
Ctrl+O / Ctrl+S — Load / Save config
Ctrl+E — Experiment window"""
