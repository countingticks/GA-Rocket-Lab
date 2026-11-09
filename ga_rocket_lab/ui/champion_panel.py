"""Champion mode side column (UI_SPEC §6): the Champions card and the Weather card."""

from __future__ import annotations

import re

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QVBoxLayout, QWidget)

from ..champion import Champion, load_champion
from ..paths import champions_dir
from . import theme
from .widgets import Card, CheckBox, DSpin, ElideLabel, Slider, StepSlider, button, label, make_menu

MAX_CHAMPIONS = 6


class Dot(QWidget):
    def __init__(self, color: str = theme.INK_4) -> None:
        super().__init__()
        self.color = color
        self.setFixedSize(10, 10)

    def set_color(self, color: str) -> None:
        self.color = color
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.qc(self.color))
        p.drawEllipse(QRectF(0, 0, 10, 10))
        p.end()


COUNT_W = 76  # "Landed" column (e.g. `13 / 14`)
PAD_W = 52  # "On pad" column


class ChampionRow(QFrame):
    clicked = Signal(object)
    context = Signal(object, object)  # row, global pos

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("ChampRow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(40)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 12, 0)
        lay.setSpacing(12)
        self.check = CheckBox("box")
        self.dot = Dot()
        self.name = ElideLabel()
        self.count = QLabel()
        self.count.setProperty("role", "mono")
        self.count.setTextFormat(Qt.TextFormat.RichText)
        self.count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.count.setFixedWidth(COUNT_W)
        self.pad = QLabel()
        self.pad.setProperty("role", "mono")
        self.pad.setTextFormat(Qt.TextFormat.RichText)
        self.pad.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.pad.setFixedWidth(PAD_W)
        lay.addWidget(self.check)
        lay.addWidget(self.dot)
        lay.addWidget(self.name, 1)
        lay.addWidget(self.count)
        lay.addWidget(self.pad)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos: self.context.emit(self, self.mapToGlobal(pos)))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self)

    def set_selected(self, on: bool) -> None:
        theme.set_variant(self, "selected", "true" if on else "false")


class ChampionPanel(QWidget):
    selection_changed = Signal()  # checked champions or crowd settings changed (worker restarts)
    weather_changed = Signal(object)
    apply_now = Signal()
    new_terrain_changed = Signal(bool)
    counters_reset = Signal()
    request_add_best = Signal()
    message = Signal(str, bool)  # toast text, is_error

    def __init__(self) -> None:
        super().__init__()
        self.champions: list[Champion] = []
        self.rows: list[ChampionRow] = []
        self.results: dict[int, list[float]] = {}  # checked position -> [episodes, landed, score_sum, on_pad]
        self._applied_weather: dict | None = None
        self._loading = False
        self.selected = -1
        self.crowd_n = 49
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        # ---- champions card
        self.card_champs = Card()
        cl = QVBoxLayout(self.card_champs)
        cl.setContentsMargins(8, 18, 8, 16)
        cl.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(12, 0, 12, 6)
        head.setSpacing(12)
        head.addWidget(label("Champions", "sub"))
        head.addStretch()
        landed_h, pad_h = label("Landed", "sub"), label("On pad", "sub")
        landed_h.setFixedWidth(COUNT_W)
        pad_h.setFixedWidth(PAD_W)
        landed_h.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        pad_h.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        pad_h.setToolTip("Landed with both legs on the pad.")
        head.addWidget(landed_h)
        head.addWidget(pad_h)
        cl.addLayout(head)
        self.list_box = QVBoxLayout()
        self.list_box.setSpacing(0)
        cl.addLayout(self.list_box)
        self.empty = label("No champions yet. Add one from a file or from your current run.", "empty", wrap=True)
        self.empty.setContentsMargins(12, 8, 12, 8)
        cl.addWidget(self.empty)
        btns = QHBoxLayout()
        btns.setContentsMargins(12, 12, 12, 0)
        btns.setSpacing(8)
        self.btn_add = button("Add", small=True)
        self.btn_reset = button("Reset counts", "ghost", small=True)
        btns.addWidget(self.btn_add)
        btns.addWidget(self.btn_reset)
        btns.addStretch()
        cl.addLayout(btns)
        root.addWidget(self.card_champs)
        self.btn_add.clicked.connect(self._add_menu)
        self.btn_reset.clicked.connect(self._reset)

        # ---- weather card
        self.card_weather = Card()
        wl = QVBoxLayout(self.card_weather)
        wl.setContentsMargins(20, 18, 20, 18)
        wl.setSpacing(8)
        wl.addWidget(label("Weather", "sub"))
        wl.addSpacing(4)
        self.grav_slider = Slider()
        self.grav_slider.setRange(-1199, -1)
        self.grav_slider.setValue(-1000)
        self.grav_spin = DSpin()
        self.grav_spin.setRange(-11.99, -0.01)
        self.grav_spin.setSingleStep(0.5)
        self.grav_spin.setDecimals(2)
        self.grav_spin.setValue(-10.0)
        self.grav_spin.setFixedWidth(76)
        self.grav_slider.valueChanged.connect(lambda v: self.grav_spin.setValue(v / 100.0))
        self.grav_spin.valueChanged.connect(lambda v: self.grav_slider.setValue(int(round(v * 100))))
        grow = QHBoxLayout()
        grow.setSpacing(10)
        grow.addWidget(self.grav_slider, 1)
        grow.addWidget(self.grav_spin)
        wl.addLayout(self._row("Gravity", grow))
        self.steps = StepSlider(readout_width=104)
        self.steps.setToolTip("Longest a landing may last (50 steps = 1 s); takes effect on the next landing.")
        wl.addLayout(self._row("Max time", self._fill(self.steps)))
        self.wind_check = CheckBox("switch")
        self.wind_power = DSpin()
        self.wind_power.setRange(0, 20)
        self.wind_power.setValue(15.0)
        self.wind_power.setDecimals(1)
        self.wind_power.setSingleStep(0.5)
        self.turb = DSpin()
        self.turb.setRange(0, 2)
        self.turb.setValue(1.5)
        self.turb.setDecimals(2)
        self.turb.setSingleStep(0.1)
        self.new_terrain = CheckBox("switch")
        self.new_terrain.setChecked(True)
        self.new_terrain.setToolTip("A fresh random terrain for every landing; off repeats the same one.")
        self.crowd_check = CheckBox("switch")
        self.crowd_check.setChecked(True)
        self.crowd_check.setToolTip("Random untrained rockets flying alongside the champions, to show the contrast.")
        self.wind_check.setToolTip("Enable wind and turbulence.")
        wl.addLayout(self._row("Wind", self._right(self.wind_check)))
        wl.addLayout(self._row("Wind power", self._fill(self.wind_power)))
        wl.addLayout(self._row("Turbulence", self._fill(self.turb)))
        wl.addLayout(self._row("New terrain", self._right(self.new_terrain)))
        wl.addLayout(self._row("Random crowd", self._right(self.crowd_check)))
        foot = QHBoxLayout()
        self.pending_label = label("Applies on the next landing", "notice")
        self.pending_label.hide()
        self.btn_apply = button("Apply now", small=True, tip="End the current landing and start a new one with the new weather.")
        foot.addWidget(self.pending_label)
        foot.addStretch()
        foot.addWidget(self.btn_apply)
        wl.addLayout(foot)
        wl.addStretch()
        root.addWidget(self.card_weather, 1)

        self.crowd_check.toggled.connect(lambda *_: self._emit_selection())
        self.new_terrain.toggled.connect(self.new_terrain_changed.emit)
        self.btn_apply.clicked.connect(self._apply_now)
        for w in (self.grav_spin, self.wind_power, self.turb):
            w.valueChanged.connect(lambda *_: self._weather_edited())
        self.wind_check.toggled.connect(lambda *_: self._weather_edited())
        self.steps.changed.connect(self._weather_edited)
        self._refresh_empty()
        self._weather_edited(silent=True)

    @staticmethod
    def _row(text: str, content) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        lab = label(text, "label")
        lab.setFixedWidth(110)
        row.addWidget(lab)
        row.addLayout(content, 1)
        return row

    @staticmethod
    def _right(w: QWidget) -> QHBoxLayout:
        l = QHBoxLayout()
        l.addStretch()
        l.addWidget(w)
        return l

    @staticmethod
    def _fill(w: QWidget) -> QHBoxLayout:
        l = QHBoxLayout()
        l.addWidget(w)
        return l

    # ---- champions ----------------------------------------------------------------------------------
    def _make_row(self, c: Champion, on: bool) -> ChampionRow:
        r = ChampionRow()
        r.check.setChecked(on)
        r.check.toggled.connect(lambda _on, row=r: self._on_check(row))
        r.clicked.connect(self._select)
        r.context.connect(self._row_menu)
        self.list_box.addWidget(r)
        return r

    def set_champions(self, champs: list[Champion], checked_paths: set[str] | None = None) -> None:
        self._loading = True
        for r in self.rows:
            r.setParent(None)
            r.deleteLater()
        self.rows = []
        self.champions = list(champs)
        for i, c in enumerate(self.champions):
            on = (str(c.path) in checked_paths) if checked_paths is not None else i < 1
            self.rows.append(self._make_row(c, on))
        self._loading = False
        self.selected = 0 if self.rows else -1
        self._refresh_items()
        self.selection_changed.emit()

    def add_champion(self, champ: Champion, checked: bool = True) -> None:
        self._loading = True
        self.champions.append(champ)
        on = checked and len(self.checked_indices()) < MAX_CHAMPIONS
        self.rows.append(self._make_row(champ, on))
        self._loading = False
        self._refresh_items()
        self.selection_changed.emit()

    def checked_indices(self) -> list[int]:
        return [i for i, r in enumerate(self.rows) if r.check.isChecked()]

    def checked_champions(self) -> list[Champion]:
        return [self.champions[i] for i in self.checked_indices()]

    def color_of(self, list_index: int) -> str | None:
        idx = self.checked_indices()
        return theme.SERIES[idx.index(list_index) % len(theme.SERIES)] if list_index in idx else None

    def _refresh_empty(self) -> None:
        self.empty.setVisible(not self.rows)

    def _refresh_items(self) -> None:
        self._refresh_empty()
        idx = self.checked_indices()
        for i, (c, r) in enumerate(zip(self.champions, self.rows)):
            col = self.color_of(i)
            r.name.set_full(c.name)
            r.dot.set_color(col or theme.INK_4)
            r.check.set_fill(col)
            r.set_selected(i == self.selected)
            v = c.val_score
            r.setToolTip("" if v is None else f"Validation score when it was saved: {v:.1f}")
            if i in idx:
                k = idx.index(i)
                n, landed, tot, on_pad = self.results.get(k, [0, 0, 0.0, 0])
                if n:
                    r.count.setText(f'{int(landed)}<span style="color:{theme.INK_4}"> / {int(n)}</span>')
                    r.pad.setText(str(int(on_pad)))
                    r.setToolTip(f"Mean score {tot / n:.1f} over {int(n)} landings; {int(landed)} landed, "
                                 f"{int(on_pad)} of them on the pad")
                else:
                    r.count.setText(f'<span style="color:{theme.INK_4}">—</span>')
                    r.pad.setText(f'<span style="color:{theme.INK_4}">—</span>')
            else:
                r.count.setText(f'<span style="color:{theme.INK_4}">off</span>')
                r.pad.setText("")

    def _select(self, row: ChampionRow) -> None:
        self.selected = self.rows.index(row)
        self._refresh_items()

    def _on_check(self, row: ChampionRow) -> None:
        if self._loading:
            return
        if len(self.checked_indices()) > MAX_CHAMPIONS:
            self._loading = True
            row.check.setChecked(False)
            self._loading = False
            self.message.emit(f"At most {MAX_CHAMPIONS} champions can fly together.", False)
            return
        self._emit_selection()

    def _emit_selection(self) -> None:
        self.results.clear()
        self._refresh_items()
        self.selection_changed.emit()

    def _row_menu(self, row: ChampionRow, pos) -> None:
        i = self.rows.index(row)
        self.selected = i
        self._refresh_items()
        m = make_menu(self)
        a_ren = m.addAction("Rename")
        a_save = m.addAction("Save as…")
        m.addSeparator()
        a_rm = m.addAction("Remove from list")
        act = m.exec(pos)
        if act is a_ren:
            self._rename(i)
        elif act is a_save:
            self._save_as(i)
        elif act is a_rm:
            self._remove(i)

    def _add_menu(self) -> None:
        m = make_menu(self)
        a_file = m.addAction("From file…")
        a_best = m.addAction("Current best")
        act = m.exec(self.btn_add.mapToGlobal(self.btn_add.rect().bottomLeft()))
        if act is a_file:
            self._add_file()
        elif act is a_best:
            self.request_add_best.emit()

    def _add_file(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add champion", str(champions_dir()), "Champion (*.json)")
        for p in paths:
            try:
                self.add_champion(load_champion(p))
            except Exception as exc:
                self.message.emit(f"Could not load {p}: {exc}", True)

    def _remove(self, i: int) -> None:
        if not 0 <= i < len(self.champions):
            return
        self.champions.pop(i)
        r = self.rows.pop(i)
        r.setParent(None)
        r.deleteLater()
        self.selected = min(self.selected, len(self.rows) - 1)
        self._emit_selection()

    def _save_as(self, i: int) -> None:
        c = self.champions[i]
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", c.name)
        path, _ = QFileDialog.getSaveFileName(self, "Save champion", str(champions_dir() / f"{slug}.json"), "Champion (*.json)")
        if path:
            c.save(path)
            self.message.emit("Saved as champion", False)

    def _rename(self, i: int) -> None:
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

    # ---- weather -------------------------------------------------------------------------------------
    def weather(self) -> dict:
        return {"gravity": float(self.grav_spin.value()), "enable_wind": self.wind_check.isChecked(),
                "wind_power": float(self.wind_power.value()), "turbulence_power": float(self.turb.value()), "max_steps": self.steps.value()}

    def set_weather(self, w: dict) -> None:
        self._loading = True
        self.grav_spin.setValue(w.get("gravity", -10.0))
        self.wind_check.setChecked(bool(w.get("enable_wind", False)))
        self.wind_power.setValue(w.get("wind_power", 15.0))
        self.turb.setValue(w.get("turbulence_power", 1.5))
        self.steps.set_value(w.get("max_steps", 1000))
        self._loading = False
        self._weather_edited(silent=True)

    def _weather_edited(self, silent: bool = False) -> None:
        en = self.wind_check.isChecked()
        self.wind_power.setEnabled(en)
        self.turb.setEnabled(en)
        if self._loading:
            return
        w = self.weather()
        a = self._applied_weather
        self.pending_label.setVisible(a is not None and w != a)
        for key, spin in (("gravity", self.grav_spin), ("wind_power", self.wind_power), ("turbulence_power", self.turb),
                          ("max_steps", self.steps.readout)):
            theme.set_variant(spin, "changed", "true" if a is not None and w[key] != a.get(key, 1000) else "false")
        if not silent:
            self.weather_changed.emit(w)

    def mark_weather_applied(self, changed: bool) -> None:
        if changed:
            self.results.clear()
            self._refresh_items()
        self._applied_weather = self.weather()
        self._weather_edited(silent=True)
        self.pending_label.hide()

    def _apply_now(self) -> None:
        self.weather_changed.emit(self.weather())
        self.apply_now.emit()

    # ---- results ---------------------------------------------------------------------------------------
    def set_episode(self, n: int) -> None:
        pass

    def add_results(self, res: list[tuple]) -> None:
        """One tuple per champion: (landed, score) or (landed, score, on_pad)."""
        for k, item in enumerate(res):
            landed, score = item[0], item[1]
            on_pad = item[2] if len(item) > 2 else False
            r = self.results.setdefault(k, [0, 0, 0.0, 0])
            r[0] += 1
            r[1] += 1 if landed else 0
            r[2] += score
            r[3] += 1 if (landed and on_pad) else 0
        self._refresh_items()

    def _reset(self) -> None:
        self.results.clear()
        self._refresh_items()
        self.counters_reset.emit()

    def refresh_results(self) -> None:
        self._refresh_items()

    def result_rows(self) -> list[tuple[str, str, int, int, float, int]]:
        """(name, colour, landings, landed, mean score, on pad) per checked champion."""
        rows = []
        for k, ci in enumerate(self.checked_indices()):
            n, landed, tot, on_pad = self.results.get(k, [0, 0, 0.0, 0])
            rows.append((self.champions[ci].name, self.color_of(ci) or theme.INK, int(n), int(landed),
                         tot / n if n else float("nan"), int(on_pad)))
        return rows

    def crowd_count(self) -> int:
        return self.crowd_n if self.crowd_check.isChecked() else 0
