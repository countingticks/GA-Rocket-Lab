"""Champion panel (SPEC 8.3): champion list, episode options, weather and per-weather results."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSlider, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView)

from ..champion import Champion, load_champion
from ..paths import champions_dir
from . import theme

MAX_CHAMPIONS = 6


def _swatch(color: str | None) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(QColor(color) if color else QColor(theme.BORDER))
    return QIcon(pm)


class ChampionPanel(QWidget):
    selection_changed = Signal()  # checked champions or crowd settings changed (worker restarts)
    weather_changed = Signal(object)
    apply_now = Signal()
    new_terrain_changed = Signal(bool)
    counters_reset = Signal()
    request_add_best = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.champions: list[Champion] = []
        self.results: dict[int, list[float]] = {}  # champion index -> [episodes, landed, score_sum]
        self._applied_weather: dict | None = None
        self._loading = False
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        def head(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setStyleSheet("font-weight: bold;")
            return lab

        root.addWidget(head("CHAMPIONS"))
        self.list = QListWidget()
        self.list.setMinimumHeight(110)
        self.list.setToolTip("Tick up to 6 champions to fly them together. Double-click a name to rename it.")
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.itemDoubleClicked.connect(self._rename)
        root.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.btn_add = QPushButton("Add from file…")
        self.btn_add_best = QPushButton("Add best of current run")
        self.btn_add_best.setToolTip("Adds the best-validated individual of the current (paused or finished) run.")
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_add_best)
        root.addLayout(row)
        row = QHBoxLayout()
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.setToolTip("Remove from the list (the file is not deleted).")
        self.btn_save = QPushButton("Save as…")
        row.addWidget(self.btn_remove)
        row.addWidget(self.btn_save)
        root.addLayout(row)
        self.btn_add.clicked.connect(self._add_file)
        self.btn_add_best.clicked.connect(self.request_add_best.emit)
        self.btn_remove.clicked.connect(self._remove)
        self.btn_save.clicked.connect(self._save_as)

        root.addWidget(head("EPISODES"))
        r = QHBoxLayout()
        self.new_terrain = QCheckBox("New terrain every episode")
        self.new_terrain.setChecked(True)
        self.new_terrain.setToolTip("A fresh random terrain for every episode; off repeats the same one.")
        self.episode_label = QLabel("Episode #0")
        self.episode_label.setStyleSheet(f"color: {theme.MUTED};")
        r.addWidget(self.new_terrain, 1)
        r.addWidget(self.episode_label)
        root.addLayout(r)
        r = QHBoxLayout()
        self.crowd_check = QCheckBox("Crowd from generation 0")
        self.crowd_check.setChecked(True)
        self.crowd_check.setToolTip("Random untrained rockets flying alongside the champions, to show the contrast.")
        self.crowd_spin = QSpinBox()
        self.crowd_spin.setRange(0, 100)
        self.crowd_spin.setValue(49)
        r.addWidget(self.crowd_check, 1)
        r.addWidget(self.crowd_spin)
        root.addLayout(r)
        self.btn_reset = QPushButton("Reset counters")
        root.addWidget(self.btn_reset)

        r = QHBoxLayout()
        r.addWidget(head("WEATHER"))
        self.pending_label = QLabel("Applies on next episode")
        self.pending_label.setStyleSheet(f"color: {theme.WARN};")
        self.pending_label.hide()
        r.addStretch()
        r.addWidget(self.pending_label)
        root.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel("Gravity"))
        self.grav_spin = QDoubleSpinBox()
        self.grav_spin.setRange(-11.99, -0.01)
        self.grav_spin.setSingleStep(0.5)
        self.grav_spin.setValue(-10.0)
        self.grav_slider = QSlider(Qt.Orientation.Horizontal)
        self.grav_slider.setRange(-1199, -1)
        self.grav_slider.setValue(-1000)
        self.grav_slider.valueChanged.connect(lambda v: self.grav_spin.setValue(v / 100.0))
        self.grav_spin.valueChanged.connect(lambda v: self.grav_slider.setValue(int(round(v * 100))))
        r.addWidget(self.grav_spin)
        r.addWidget(self.grav_slider, 1)
        root.addLayout(r)
        r = QHBoxLayout()
        self.wind_check = QCheckBox("Wind")
        self.wind_power = QDoubleSpinBox()
        self.wind_power.setRange(0, 20)
        self.wind_power.setValue(15.0)
        self.wind_power.setSingleStep(0.5)
        self.turb = QDoubleSpinBox()
        self.turb.setRange(0, 2)
        self.turb.setValue(1.5)
        self.turb.setSingleStep(0.1)
        r.addWidget(self.wind_check)
        r.addWidget(QLabel("power"))
        r.addWidget(self.wind_power)
        r.addWidget(QLabel("turbulence"))
        r.addWidget(self.turb)
        root.addLayout(r)
        self.btn_apply = QPushButton("Apply now")
        self.btn_apply.setToolTip("End the current episode and start a new one with the new weather.")
        root.addWidget(self.btn_apply)

        root.addWidget(head("RESULTS (this weather)"))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Champion", "Landed", "Mean score"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(110)
        root.addWidget(self.table, 1)

        self.crowd_check.toggled.connect(lambda *_: self._emit_selection())
        self.crowd_spin.valueChanged.connect(lambda *_: self._emit_selection())
        self.new_terrain.toggled.connect(self.new_terrain_changed.emit)
        self.btn_reset.clicked.connect(self._reset)
        self.btn_apply.clicked.connect(self._apply_now)
        for w in (self.grav_spin, self.wind_power, self.turb):
            w.valueChanged.connect(lambda *_: self._weather_edited())
        self.wind_check.toggled.connect(lambda *_: self._weather_edited())
        self._update_buttons()

    # ---- champions ----------------------------------------------------------------------------------
    def set_champions(self, champs: list[Champion], checked_paths: set[str] | None = None) -> None:
        self._loading = True
        self.champions = list(champs)
        self.list.clear()
        for i, c in enumerate(self.champions):
            it = QListWidgetItem()
            on = (str(c.path) in checked_paths) if checked_paths is not None else i < 1
            it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        self._loading = False
        self._refresh_items()
        self._update_buttons()
        self.selection_changed.emit()

    def add_champion(self, champ: Champion, checked: bool = True) -> None:
        self._loading = True
        self.champions.append(champ)
        it = QListWidgetItem()
        n_checked = len(self.checked_indices())
        it.setCheckState(Qt.CheckState.Checked if checked and n_checked < MAX_CHAMPIONS else Qt.CheckState.Unchecked)
        self.list.addItem(it)
        self._loading = False
        self._refresh_items()
        self._update_buttons()
        self.selection_changed.emit()

    def checked_indices(self) -> list[int]:
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def checked_champions(self) -> list[Champion]:
        return [self.champions[i] for i in self.checked_indices()]

    def color_of(self, list_index: int) -> str | None:
        idx = self.checked_indices()
        return theme.SERIES_COLORS[idx.index(list_index) % len(theme.SERIES_COLORS)] if list_index in idx else None

    def _refresh_items(self) -> None:
        self._loading = True
        for i, c in enumerate(self.champions):
            it = self.list.item(i)
            v = c.val_score
            it.setText(f"{c.name}" + (f"   val {v:.1f}" if v is not None else ""))
            it.setIcon(_swatch(self.color_of(i)))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        self._loading = False

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        if self._loading:
            return
        if len(self.checked_indices()) > MAX_CHAMPIONS:
            self._loading = True
            item.setCheckState(Qt.CheckState.Unchecked)
            self._loading = False
            QMessageBox.information(self, "Champions", f"At most {MAX_CHAMPIONS} champions can fly together.")
            return
        self._refresh_items()
        self._emit_selection()

    def _emit_selection(self) -> None:
        self.results.clear()
        self._refresh_results()
        self.selection_changed.emit()

    def _add_file(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add champion", str(champions_dir()), "Champion (*.json)")
        for p in paths:
            try:
                self.add_champion(load_champion(p))
            except Exception as exc:
                QMessageBox.warning(self, "Champion", f"Could not load {p}: {exc}")

    def _current_index(self) -> int:
        return self.list.currentRow()

    def _remove(self) -> None:
        i = self._current_index()
        if i < 0:
            return
        self.champions.pop(i)
        self.list.takeItem(i)
        self._refresh_items()
        self._update_buttons()
        self._emit_selection()

    def _save_as(self) -> None:
        i = self._current_index()
        if i < 0:
            return
        c = self.champions[i]
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", c.name)
        path, _ = QFileDialog.getSaveFileName(self, "Save champion", str(champions_dir() / f"{slug}.json"), "Champion (*.json)")
        if path:
            c.save(path)

    def _rename(self, item: QListWidgetItem) -> None:
        i = self.list.row(item)
        c = self.champions[i]
        name, ok = QInputDialog.getText(self, "Rename champion", "Name:", text=c.name)
        if ok and name.strip():
            c.name = name.strip()
            if c.path is not None and c.path.exists():
                try:
                    c.save(c.path)
                except OSError:
                    pass
            self._refresh_items()
            self._refresh_results()

    def _update_buttons(self) -> None:
        has = self.list.count() > 0
        self.btn_remove.setEnabled(has)
        self.btn_save.setEnabled(has)

    # ---- weather -------------------------------------------------------------------------------------
    def weather(self) -> dict:
        return {"gravity": float(self.grav_spin.value()), "enable_wind": self.wind_check.isChecked(),
                "wind_power": float(self.wind_power.value()), "turbulence_power": float(self.turb.value())}

    def set_weather(self, w: dict) -> None:
        self._loading = True
        self.grav_spin.setValue(w.get("gravity", -10.0))
        self.wind_check.setChecked(bool(w.get("enable_wind", False)))
        self.wind_power.setValue(w.get("wind_power", 15.0))
        self.turb.setValue(w.get("turbulence_power", 1.5))
        self._loading = False
        self._weather_edited(silent=True)

    def _weather_edited(self, silent: bool = False) -> None:
        en = self.wind_check.isChecked()
        self.wind_power.setEnabled(en)
        self.turb.setEnabled(en)
        if self._loading:
            return
        self.pending_label.setVisible(self._applied_weather is not None and self.weather() != self._applied_weather)
        if not silent:
            self.weather_changed.emit(self.weather())

    def mark_weather_applied(self, changed: bool) -> None:
        if changed:
            self.results.clear()
            self._refresh_results()
        self._applied_weather = self.weather()
        self.pending_label.hide()

    def _apply_now(self) -> None:
        self.weather_changed.emit(self.weather())
        self.apply_now.emit()

    # ---- results ---------------------------------------------------------------------------------------
    def set_episode(self, n: int) -> None:
        self.episode_label.setText(f"Episode #{n}")

    def add_results(self, res: list[tuple[bool, float]]) -> None:
        for k, (landed, score) in enumerate(res):
            r = self.results.setdefault(k, [0, 0, 0.0])
            r[0] += 1
            r[1] += 1 if landed else 0
            r[2] += score
        self._refresh_results()

    def _reset(self) -> None:
        self.results.clear()
        self._refresh_results()
        self.counters_reset.emit()

    def result_rows(self) -> list[tuple[str, str, int, int, float]]:
        """(name, colour, episodes, landed, mean score) per checked champion."""
        rows = []
        for k, ci in enumerate(self.checked_indices()):
            n, landed, tot = self.results.get(k, [0, 0, 0.0])
            rows.append((self.champions[ci].name, self.color_of(ci) or theme.TEXT, int(n), int(landed),
                         tot / n if n else float("nan")))
        return rows

    def _refresh_results(self) -> None:
        rows = self.result_rows()
        self.table.setRowCount(len(rows))
        for r, (name, color, n, landed, mean) in enumerate(rows):
            it = QTableWidgetItem(f"■ {name}")
            it.setForeground(QColor(color))
            self.table.setItem(r, 0, it)
            self.table.setItem(r, 1, QTableWidgetItem(f"{landed}/{n}"))
            self.table.setItem(r, 2, QTableWidgetItem("–" if n == 0 else f"{mean:.1f}"))

    # ---- enable/disable ------------------------------------------------------------------------------------
    def set_enabled_for_run(self, running: bool) -> None:
        pass

    def crowd_count(self) -> int:
        return self.crowd_spin.value() if self.crowd_check.isChecked() else 0
