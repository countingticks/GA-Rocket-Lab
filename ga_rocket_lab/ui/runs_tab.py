"""Runs tab: table of saved runs with curve overlay on the Fitness chart (SPEC 7)."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHeaderView, QInputDialog, QMenu, QMessageBox,
                               QTableView, QVBoxLayout, QWidget)

from ..champion import load_champion
from ..config import Config
from ..ga.history import ConfigChange, read_stats_csv
from ..paths import champions_dir, runs_dir
from . import theme

log = logging.getLogger(__name__)

COLUMNS = ["", "Name", "Date", "Algorithm", "Selection", "Crossover", "Mutation", "Pop", "Elites", "Gens", "Best ever",
           "Final score", "Solved", "Time", "⚠", "Status"]
MAX_OVERLAYS = 6


@dataclass
class RunRow:
    name: str
    folder: Path | None
    date: str = ""
    algorithm: str = ""
    selection: str = ""
    crossover: str = ""
    mutation: str = ""
    pop: int = 0
    elites: int = 0
    gens: int = 0
    best_ever: float | None = None
    final_score: float | None = None
    solved: bool | None = None
    time_s: float = 0.0
    tweaked: bool = False
    status: str = ""
    live: bool = False
    checked: bool = False
    color: str | None = None
    cfg: Config | None = field(default=None, repr=False)


def describe(cfg: Config) -> tuple[str, str, str, str]:
    alg = {"ga": "GA", "hill_climbing": "Hill climbing", "random_search": "Random search"}[cfg.algorithm]
    if cfg.algorithm != "ga":
        sel = cx = "–"
    else:
        s = cfg.selection
        sel = {"roulette": "roulette", "rank": f"rank s={s.s:g}", "tournament": f"tournament k={s.k}",
               "truncation": f"truncation τ={s.tau:g}", "random": "random"}[s.method]
        cx = cfg.crossover.method
    m = cfg.mutation
    mut = {"gaussian": f"gauss p={m.rate:g} σ={m.sigma:g}", "uniform_reset": f"reset p={m.rate:g}", "none": "none"}[m.method]
    return alg, sel, cx, mut


def row_from_folder(folder: Path) -> RunRow | None:
    try:
        cfg = Config.load(folder / "config.json")
        summ = json.loads((folder / "summary.json").read_text(encoding="utf-8")) if (folder / "summary.json").exists() else {}
    except Exception as exc:
        log.warning("skipping run %s: %s", folder, exc)
        return None
    alg, sel, cx, mut = describe(cfg)
    stamp = folder.name.split("_", 1)[0]
    date = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}" if re.match(r"\d{8}-\d{6}", stamp) else ""
    return RunRow(summ.get("name", folder.name), folder, date, alg, sel, cx, mut, cfg.population_size, cfg.elitism,
                  summ.get("generations", 0), summ.get("best_ever"), summ.get("final_score"), summ.get("solved"),
                  summ.get("time_s", 0.0), bool(summ.get("tweaked")), summ.get("status", "?"), cfg=cfg)


class RunsModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[RunRow] = []

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section]
        return None

    def flags(self, index):
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if index.column() == 0:
            f |= Qt.ItemFlag.ItemIsUserCheckable
        return f

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        r = self.rows[index.row()]
        c = index.column()
        if role == Qt.ItemDataRole.CheckStateRole and c == 0:
            return Qt.CheckState.Checked if r.checked else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.ForegroundRole:
            if c == 0 and r.checked and r.color:
                return QColor(r.color)
            if c == 12 and r.solved is not None:
                return QColor(theme.OK if r.solved else theme.BAD)
            if c in (10, 11):
                v = r.best_ever if c == 10 else r.final_score
                if v is not None and v >= 200:
                    return QColor(theme.OK)
            if c == 14 and r.tweaked:
                return QColor(theme.WARN)
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole and c in (7, 8, 9, 10, 11, 13):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if c == 0:
            return "●" if r.live else ""
        if c == 1:
            return r.name
        if c == 10:
            return "–" if r.best_ever is None else f"{r.best_ever:.1f}"
        if c == 11:
            return "–" if r.final_score is None else f"{r.final_score:.1f}"
        if c == 12:
            return "–" if r.solved is None else ("✓" if r.solved else "✗")
        if c == 13:
            m, s = divmod(int(r.time_s), 60)
            return f"{m:02d}:{s:02d}"
        if c == 14:
            return "⚠ tweaked" if r.tweaked else ""
        return [None, None, r.date, r.algorithm, r.selection, r.crossover, r.mutation, r.pop, r.elites, r.gens, None,
                None, None, None, None, ("● live" if r.live else r.status)][c]

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):  # noqa: N802
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            self.parent().set_checked(index.row(), value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked)
            return True
        return False


class RunsTab(QWidget):
    overlays_changed = Signal(object)  # list[(name, colour, best_ever_array)]
    load_config_requested = Signal(object)
    changes_requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.model = RunsModel()
        self.model.setParent(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.doubleClicked.connect(self._double)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        for i, w in enumerate([28, 230, 120, 110, 120, 90, 150, 40, 50, 50, 80, 80, 55, 55, 85, 80]):
            self.table.setColumnWidth(i, w)
        self.can_load_config = lambda: True
        self._stats_cache: dict[str, np.ndarray] = {}
        self.reload()

    # ---- data ---------------------------------------------------------------------------------------
    def reload(self) -> None:
        live = [r for r in self.model.rows if r.live]
        checked = {str(r.folder) for r in self.model.rows if r.checked}
        rows = []
        root = runs_dir()
        if root.exists():
            for f in sorted(root.iterdir(), reverse=True):
                if f.is_dir() and (f / "config.json").exists():
                    r = row_from_folder(f)
                    if r is not None:
                        r.checked = str(f) in checked
                        rows.append(r)
        self.model.beginResetModel()
        self.model.rows = live + [r for r in rows if not any(r.folder == l.folder for l in live)]
        self._assign_colors()
        self.model.endResetModel()
        self._emit_overlays()

    def set_live(self, name: str, cfg: Config, folder: str | None) -> None:
        self.model.beginResetModel()
        self.model.rows = [r for r in self.model.rows if not r.live]
        alg, sel, cx, mut = describe(cfg)
        row = RunRow(name, Path(folder) if folder else None, "now", alg, sel, cx, mut, cfg.population_size, cfg.elitism,
                     0, None, None, None, 0.0, False, "live", live=True, cfg=cfg)
        self.model.rows.insert(0, row)
        self.model.endResetModel()

    def update_live(self, gens: int, best_ever: float, time_s: float, tweaked: bool) -> None:
        for i, r in enumerate(self.model.rows):
            if r.live:
                r.gens, r.best_ever, r.time_s, r.tweaked = gens, best_ever, time_s, tweaked
                self.model.dataChanged.emit(self.model.index(i, 0), self.model.index(i, len(COLUMNS) - 1))
                break

    def clear_live(self) -> None:
        self.model.beginResetModel()
        self.model.rows = [r for r in self.model.rows if not r.live]
        self.model.endResetModel()

    # ---- overlays -----------------------------------------------------------------------------------
    def set_checked(self, row: int, on: bool) -> None:
        r = self.model.rows[row]
        if on and sum(x.checked for x in self.model.rows) >= MAX_OVERLAYS:
            QMessageBox.information(self, "Runs", f"At most {MAX_OVERLAYS} runs can be overlaid.")
            return
        r.checked = on
        self._assign_colors()
        self.model.dataChanged.emit(self.model.index(0, 0), self.model.index(len(self.model.rows) - 1, 0))
        self._emit_overlays()

    def _double(self, index: QModelIndex) -> None:
        r = self.model.rows[index.row()]
        if r.folder is not None:
            self.set_checked(index.row(), not r.checked)

    def _assign_colors(self) -> None:
        k = 0
        for r in self.model.rows:
            if r.checked:
                r.color = theme.SERIES_COLORS[k % len(theme.SERIES_COLORS)]
                k += 1
            else:
                r.color = None

    def _best_ever(self, r: RunRow) -> np.ndarray | None:
        if r.folder is None or not (r.folder / "stats.csv").exists():
            return None
        try:
            return np.array([s.best_ever for s in read_stats_csv(r.folder / "stats.csv")])
        except Exception as exc:
            log.warning("cannot read stats of %s: %s", r.folder, exc)
            return None

    def _emit_overlays(self) -> None:
        items = []
        for r in self.model.rows:
            if r.checked and r.color:
                y = self._best_ever(r)
                if y is not None:
                    items.append((r.name, r.color, y))
        self.overlays_changed.emit(items)

    # ---- context menu ---------------------------------------------------------------------------------
    def _menu(self, pos) -> None:
        idx = self.table.indexAt(pos)
        if not idx.isValid():
            return
        r = self.model.rows[idx.row()]
        if r.folder is None:
            return
        m = QMenu(self)
        a_ren = m.addAction("Rename…")
        a_load = m.addAction("Load config into panel")
        a_load.setEnabled(bool(self.can_load_config()) and not r.live)
        a_champ = m.addAction("Save champion…")
        a_champ.setEnabled((r.folder / "best.json").exists())
        a_chg = m.addAction("Show changes")
        a_chg.setEnabled(r.tweaked)
        a_open = m.addAction("Open folder")
        m.addSeparator()
        a_del = m.addAction("Delete…")
        a_del.setEnabled(not r.live)
        act = m.exec(self.table.viewport().mapToGlobal(pos))
        if act is a_ren:
            self._rename(r)
        elif act is a_load and r.cfg is not None:
            self.load_config_requested.emit(r.cfg)
        elif act is a_champ:
            self._save_champion(r)
        elif act is a_chg:
            self._show_changes(r)
        elif act is a_open:
            os.startfile(str(r.folder))  # noqa: S606 - Windows-only convenience
        elif act is a_del:
            if QMessageBox.question(self, "Delete run", f"Delete '{r.name}' and its folder?\nThis cannot be undone.") == QMessageBox.StandardButton.Yes:
                shutil.rmtree(r.folder, ignore_errors=True)
                self.reload()

    def _rename(self, r: RunRow) -> None:
        name, ok = QInputDialog.getText(self, "Rename run", "New name:", text=r.name)
        if ok and name.strip() and r.folder is not None:
            p = r.folder / "summary.json"
            d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            d["name"] = name.strip()
            p.write_text(json.dumps(d, indent=2), encoding="utf-8")
            self.reload()

    def _save_champion(self, r: RunRow) -> None:
        assert r.folder is not None
        name, ok = QInputDialog.getText(self, "Save champion", "Champion name:", text=r.name)
        if not ok or not name.strip():
            return
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
        path, _ = QFileDialog.getSaveFileName(self, "Save champion", str(champions_dir() / f"{slug}.json"), "Champion (*.json)")
        if not path:
            return
        champ = load_champion(r.folder / "best.json")
        champ.name = name.strip()
        champ.source["run"] = str(r.folder)
        champ.source["final_score"] = r.final_score
        champ.save(path)
        QMessageBox.information(self, "Champion saved", f"Saved to {path}")

    def _show_changes(self, r: RunRow) -> None:
        assert r.folder is not None
        try:
            ch = [ConfigChange.from_dict(c) for c in json.loads((r.folder / "changes.json").read_text(encoding="utf-8"))]
        except Exception:
            ch = []
        self.changes_requested.emit(ch)
        text = "\n".join(f"generation {c.gen}: {c.label()}" for c in ch) or "No changes."
        QMessageBox.information(self, f"Changes — {r.name}", text)
