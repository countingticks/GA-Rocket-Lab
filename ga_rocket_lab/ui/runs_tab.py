"""Runs page (UI_SPEC §7): table of saved runs + detail card + comparison chart."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import (QAbstractTableModel, QModelIndex, QRectF, QSortFilterProxyModel, Qt, Signal)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QInputDialog, QLineEdit, QMessageBox,
                               QStyledItemDelegate, QTableView, QVBoxLayout, QWidget)

from ..champion import load_champion
from ..config import Config
from ..criteria import is_solved
from ..ga.history import ConfigChange, read_stats_csv
from ..paths import champions_dir, runs_dir
from . import theme
from .charts import CompareChart, LegendRow
from .score_card import fmt
from .widgets import Card, button, label, make_menu

log = logging.getLogger(__name__)

COLUMNS = ["", "Run", "Started", "Setup", "Generations", "Final score", "Result"]
MAX_OVERLAYS = 6
SOLVED = 200.0
SORT_ROLE = Qt.ItemDataRole.UserRole + 1


@dataclass
class RunRow:
    name: str
    folder: Path | None
    stamp: str = ""  # sortable, e.g. 20260507-140102
    started: str = ""
    setup: str = ""
    gens: int = 0
    best_ever: float | None = None
    final_score: float | None = None
    solved: bool | None = None
    time_s: float = 0.0
    tweaked: bool = False
    status: str = ""  # running | finished | stopped | error | interrupted
    live: bool = False
    checked: bool = False
    color: str | None = None
    cfg: Config | None = field(default=None, repr=False)
    on_pad_rate: float | None = None  # final on-pad rate (None for runs saved before it was recorded)

    # ---- display -------------------------------------------------------------------------------------
    @property
    def result(self) -> str:
        if self.live:
            text = "Training"
        elif self.status == "interrupted":
            text = "Interrupted"
        elif self.status == "error":
            text = "Error"
        elif self.solved:
            text = "Solved"
        elif self.status == "stopped":
            text = "Stopped"
        else:
            text = "Not solved"
        return text + (" · changed" if self.tweaked and not self.live else "")

    @property
    def result_color(self) -> str:
        if self.live:
            return theme.FLARE
        if self.tweaked:
            return theme.FLARE
        if self.status == "error":
            return theme.BAD
        if self.solved and self.status not in ("interrupted",):
            return theme.GOOD
        return theme.INK_3


def describe(cfg: Config) -> str:
    """`Tournament · uniform · σ 0.20` — plain-language setup."""
    m = cfg.mutation
    mut = {"gaussian": f"σ {m.sigma:g}", "uniform_reset": f"reset {m.rate:g}", "none": "no mutation"}[m.method]
    if cfg.algorithm == "hill_climbing":
        return f"Hill climbing · {mut}"
    if cfg.algorithm == "random_search":
        return "Random search"
    return f"{cfg.selection.method.capitalize()} · {cfg.crossover.method} · {mut}"


def row_from_folder(folder: Path, live_folders: set[Path] | None = None) -> RunRow | None:
    try:
        cfg = Config.load(folder / "config.json")
        summ = json.loads((folder / "summary.json").read_text(encoding="utf-8")) if (folder / "summary.json").exists() else {}
    except Exception as exc:
        log.warning("skipping run %s: %s", folder, exc)
        return None
    stamp = folder.name.split("_", 1)[0]
    started = ""
    if re.match(r"\d{8}-\d{6}", stamp):
        try:
            d = datetime.strptime(stamp[:15], "%Y%m%d-%H%M%S")
            started = f"{d.strftime('%b')} {d.day}, {d.strftime('%H:%M')}"
        except ValueError:
            pass
    status = summ.get("status", "running" if not summ else "?")
    if status == "running" and folder not in (live_folders or set()):
        status = "interrupted"  # the process that wrote it died before finishing
    return RunRow(summ.get("name", folder.name), folder, stamp, started, describe(cfg), summ.get("generations", 0),
                  summ.get("best_ever"), summ.get("final_score"), summ.get("solved"), summ.get("time_s", 0.0),
                  bool(summ.get("tweaked")), status, cfg=cfg,
                  on_pad_rate=summ.get("final_on_pad_rate"))


class RunsModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[RunRow] = []

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return COLUMNS[section]
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return int((Qt.AlignmentFlag.AlignRight if section in (4, 5) else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        return None

    def flags(self, index):
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        r = self.rows[index.row()]
        c = index.column()
        if role == Qt.ItemDataRole.ToolTipRole and c in (1, 3, 6):
            return [None, r.name, None, r.setup, None, None, r.result][c]
        if role == Qt.ItemDataRole.ForegroundRole:
            if c == 1:
                return QColor(theme.INK)
            if c == 5:
                return QColor(theme.GOOD if (r.final_score is not None and r.final_score >= SOLVED and r.solved is not False) else theme.INK_2)
            if c == 6:
                return QColor(r.result_color)
            return QColor(theme.INK_2)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignRight if c in (4, 5) else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.FontRole and c in (4, 5):
            return theme.mono(13)
        if role == SORT_ROLE:
            return [r.checked, r.name.lower(), r.stamp, r.setup, r.gens, -1e9 if r.final_score is None else r.final_score,
                    r.result][c]
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return [None, r.name, r.started or "now", r.setup, str(r.gens) if r.gens else "—", fmt(r.final_score), r.result][c]


class _Delegate(QStyledItemDelegate):
    def __init__(self, page: "RunsPage") -> None:
        super().__init__(page.table)
        self.page = page

    def paint(self, painter, option, index) -> None:
        from PySide6.QtWidgets import QStyle

        if option.state & (QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_MouseOver):
            # row highlight with rounded ends: draw one wide rounded rect per cell, clipped to the cell
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(option.rect)
            last = index.column() == len(COLUMNS) - 1
            painter.setClipRect(r)
            wide = r.adjusted(0 if index.column() == 0 else -20, 3, 20 if not last else 0, -3)
            if index.column() == 0:
                wide.setRight(r.right() + 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme.qc(theme.HOVER))
            painter.drawRoundedRect(wide, 10, 10)
            painter.restore()
        super().paint(painter, option, index)
        if index.column() != 0:
            return
        src = self.page.proxy.mapToSource(index)
        r = self.page.model.rows[src.row()]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(option.rect.center().x() - 8, option.rect.center().y() - 8, 16, 16)
        fill = theme.qc(r.color or theme.INK_2) if r.checked else theme.qc(theme.FIELD)
        painter.setPen(QPen(fill if r.checked else theme.qc(theme.LINE_2), 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
        if r.checked:
            painter.setPen(QPen(theme.qc(theme.BG), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            c = box.center()
            from PySide6.QtCore import QPointF
            from PySide6.QtGui import QPolygonF
            painter.drawPolyline(QPolygonF([QPointF(c.x() - 3.2, c.y() + 0.2), QPointF(c.x() - 0.8, c.y() + 2.6),
                                            QPointF(c.x() + 3.4, c.y() - 2.4)]))
        painter.restore()

    def editorEvent(self, event, model, option, index) -> bool:  # noqa: N802
        if index.column() == 0 and event.type() == event.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            src = self.page.proxy.mapToSource(index)
            self.page.set_checked(src.row(), not self.page.model.rows[src.row()].checked)
            return True
        return super().editorEvent(event, model, option, index)


class RunsPage(QWidget):
    load_config_requested = Signal(object)
    changes_requested = Signal(object)
    message = Signal(str, bool)

    def __init__(self) -> None:
        super().__init__()
        self.model = RunsModel()
        self.model.setParent(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(SORT_ROLE)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setFilterKeyColumn(-1)
        self.can_load_config = lambda: True
        self._stats_cache: dict[str, np.ndarray] = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(20, 0, 20, 20)
        root.setSpacing(16)

        # ---- table card
        self.card = Card()
        cl = QVBoxLayout(self.card)
        cl.setContentsMargins(12, 12, 12, 8)
        cl.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(14, 8, 14, 12)
        head.addWidget(label("Runs", "title"))
        head.addSpacing(12)
        head.addWidget(label("Tick up to six to compare", "sub"))
        head.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search runs")
        self.search.setProperty("search", "true")
        self.search.setFixedSize(260, 36)
        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        head.addWidget(self.search)
        cl.addLayout(head)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(48)
        hh = self.table.horizontalHeader()
        hh.setFixedHeight(40)
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        hh.setSortIndicatorShown(False)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.doubleClicked.connect(self._double)
        self.table.setItemDelegate(_Delegate(self))
        for i, w in enumerate([44, 260, 120, 250, 110, 110, 130]):
            self.table.setColumnWidth(i, w)
        self.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        cl.addWidget(self.table, 1)
        self.empty = label("No runs yet. Train something and it shows up here.", "empty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(self.empty)
        root.addWidget(self.card, 1)

        # ---- side column
        side = QVBoxLayout()
        side.setSpacing(16)
        self.detail = Card()
        dl = QVBoxLayout(self.detail)
        dl.setContentsMargins(24, 24, 24, 22)
        dl.setSpacing(0)
        self.d_name = label("", "sub")
        self.d_score = label("—", "mono")
        self.d_score.setFont(theme.mono(52, 500, 96))
        self.d_sub = label("Select a run to see its result.", "sub")
        self.d_sub.setTextFormat(Qt.TextFormat.RichText)
        dl.addWidget(self.d_name)
        dl.addWidget(self.d_score)
        dl.addSpacing(4)
        dl.addWidget(self.d_sub)
        dl.addSpacing(20)
        brow = QHBoxLayout()
        brow.setSpacing(8)
        self.btn_use = button("Use these settings", small=True)
        self.btn_champ = button("Save as champion", small=True)
        self.btn_delete = button("Delete", "danger", small=True)
        brow.addWidget(self.btn_use)
        brow.addWidget(self.btn_champ)
        brow.addStretch()
        brow.addWidget(self.btn_delete)
        dl.addLayout(brow)
        side.addWidget(self.detail)
        self.chart_card = Card()
        cc = QVBoxLayout(self.chart_card)
        cc.setContentsMargins(8, 18, 8, 12)
        cc.setSpacing(0)
        cc.addWidget(label("Best score over time", "sub"))
        cc.itemAt(0).widget().setContentsMargins(12, 0, 12, 0)
        self.legend = LegendRow()
        cc.addWidget(self.legend)
        self.chart = CompareChart()
        cc.addWidget(self.chart, 1)
        side.addWidget(self.chart_card, 1)
        self.side = QWidget()
        self.side.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        self.side.setFixedWidth(400)
        root.addWidget(self.side)

        self.btn_use.clicked.connect(self._use_settings)
        self.btn_champ.clicked.connect(lambda: self._with_selected(self._save_champion))
        self.btn_delete.clicked.connect(lambda: self._with_selected(self._delete))
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._update_detail())
        self.reload()

    # ---- data ---------------------------------------------------------------------------------------
    def reload(self) -> None:
        live = [r for r in self.model.rows if r.live]
        live_folders = {r.folder for r in live if r.folder is not None}
        checked = {str(r.folder) for r in self.model.rows if r.checked}
        sel = self._selected_folder()
        rows = []
        root = runs_dir()
        if root.exists():
            for f in sorted(root.iterdir(), reverse=True):
                if f.is_dir() and (f / "config.json").exists():
                    r = row_from_folder(f, live_folders)
                    if r is not None:
                        r.checked = str(f) in checked
                        rows.append(r)
        self.model.beginResetModel()
        self.model.rows = live + [r for r in rows if not any(r.folder == l.folder for l in live)]
        self._assign_colors()
        self.model.endResetModel()
        self.empty.setVisible(not self.model.rows)
        self.table.setVisible(bool(self.model.rows))
        self._reselect(sel)
        self._emit_overlays()
        self._update_detail()

    def set_live(self, name: str, cfg: Config, folder: str | None) -> None:
        self.model.beginResetModel()
        self.model.rows = [r for r in self.model.rows if not r.live]
        row = RunRow(name, Path(folder) if folder else None, "99999999-999999", "now", describe(cfg), 0, None, None, None,
                     0.0, False, "running", live=True, cfg=cfg)
        self.model.rows.insert(0, row)
        self.model.endResetModel()
        self.empty.hide()
        self.table.show()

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

    def set_checked_enabled(self, _on: bool) -> None:
        pass

    # ---- selection ---------------------------------------------------------------------------------
    def _selected_row(self) -> RunRow | None:
        idx = self.table.currentIndex()
        if not idx.isValid() or not self.table.selectionModel().isSelected(idx):
            sel = self.table.selectionModel().selectedRows()
            if not sel:
                return None
            idx = sel[0]
        return self.model.rows[self.proxy.mapToSource(idx).row()]

    def _selected_folder(self) -> Path | None:
        r = self._selected_row()
        return r.folder if r is not None else None

    def _reselect(self, folder: Path | None) -> None:
        if folder is None:
            return
        for i, r in enumerate(self.model.rows):
            if r.folder == folder:
                pi = self.proxy.mapFromSource(self.model.index(i, 0))
                if pi.isValid():
                    self.table.selectRow(pi.row())
                return

    def select_first(self) -> None:
        if self.proxy.rowCount():
            self.table.selectRow(0)

    def _with_selected(self, fn) -> None:
        r = self._selected_row()
        if r is not None and r.folder is not None:
            fn(r)

    def _gen_solved(self, r: RunRow) -> int | None:
        if r.folder is None or not (r.folder / "stats.csv").exists():
            return None
        try:
            for s in read_stats_csv(r.folder / "stats.csv"):
                if s.val_score == s.val_score and (r.cfg is None or is_solved(r.cfg, s.val_score, s.val_on_pad, SOLVED)):
                    return s.gen
        except Exception:
            return None
        return None

    def _update_detail(self) -> None:
        r = self._selected_row()
        has = r is not None and r.folder is not None
        for b in (self.btn_use, self.btn_champ, self.btn_delete):
            b.setEnabled(has and not (r and r.live))
        if r is None:
            self.d_name.setText("")
            self.d_score.setText("—")
            self.d_sub.setText("Select a run to see its result.")
            return
        self.d_name.setText(r.name)
        self.d_name.setToolTip(r.name)
        score = r.final_score if r.final_score is not None else r.best_ever
        self.d_score.setText(fmt(score))
        theme.set_variant(self.d_score, "tone", "good" if r.solved else "")
        m, s = divmod(int(r.time_s), 60)
        dur = f"{m} min {s:02d} s" if m else f"{s} s"
        if r.live:
            self.d_sub.setText(f'<span style="color:{theme.FLARE}">Training</span> · {r.gens} generations')
        elif r.solved:
            g = self._gen_solved(r)
            at = f" at generation {g}" if g is not None else ""
            self.d_sub.setText(f'<span style="color:{theme.GOOD}">Solved</span>{at} · {dur}')
        else:
            head = r.result.split(' · ')[0]
            if (head == "Not solved" and r.on_pad_rate is not None and r.final_score is not None
                    and r.final_score >= SOLVED):
                head = f"Not solved — only {round(100 * r.on_pad_rate)}% on pad"
            self.d_sub.setText(f"{head} · {r.gens} generations · {dur}")
        if r.on_pad_rate is not None and not r.live and "% on pad" not in self.d_sub.text():
            self.d_sub.setText(self.d_sub.text() + f" · {round(100 * r.on_pad_rate)}% on pad")
        ok = self.can_load_config() and not r.live
        self.btn_use.setEnabled(has and ok)
        self.btn_use.setToolTip("" if ok else "Finish or reset the current run first")
        self.btn_champ.setEnabled(has and r.folder is not None and (r.folder / "best.json").exists())

    # ---- overlays -----------------------------------------------------------------------------------
    def set_checked(self, row: int, on: bool) -> None:
        r = self.model.rows[row]
        if on and sum(x.checked for x in self.model.rows) >= MAX_OVERLAYS:
            self.message.emit(f"At most {MAX_OVERLAYS} runs can be compared.", False)
            return
        r.checked = on
        self._assign_colors()
        self.model.dataChanged.emit(self.model.index(0, 0), self.model.index(len(self.model.rows) - 1, 0))
        self._emit_overlays()

    def _double(self, index: QModelIndex) -> None:
        src = self.proxy.mapToSource(index)
        r = self.model.rows[src.row()]
        if r.folder is not None:
            self.set_checked(src.row(), not r.checked)

    def _assign_colors(self) -> None:
        k = 0
        for r in self.model.rows:
            if r.checked:
                r.color = theme.SERIES[k % len(theme.SERIES)]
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
        self.chart.set_curves(items)
        self.legend.set_items([(n, c, False) for n, c, _ in items])

    # ---- actions ------------------------------------------------------------------------------------
    def _menu(self, pos) -> None:
        idx = self.table.indexAt(pos)
        if not idx.isValid():
            return
        self.table.selectRow(idx.row())
        r = self.model.rows[self.proxy.mapToSource(idx).row()]
        if r.folder is None:
            return
        m = make_menu(self)
        a_ren = m.addAction("Rename…")
        a_load = m.addAction("Use these settings")
        a_load.setEnabled(bool(self.can_load_config()) and not r.live)
        a_champ = m.addAction("Save as champion")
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
        elif act is a_load:
            self._use_settings()
        elif act is a_champ:
            self._save_champion(r)
        elif act is a_chg:
            self._show_changes(r)
        elif act is a_open:
            os.startfile(str(r.folder))  # noqa: S606 - Windows-only convenience
        elif act is a_del:
            self._delete(r)

    def _use_settings(self) -> None:
        r = self._selected_row()
        if r is not None and r.cfg is not None and self.can_load_config():
            self.load_config_requested.emit(r.cfg)

    def _delete(self, r: RunRow) -> None:
        if r.folder is None or r.live:
            return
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
        from PySide6.QtWidgets import QFileDialog

        assert r.folder is not None
        name, ok = QInputDialog.getText(self, "Save as champion", "Champion name:", text=r.name)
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
        self.message.emit("Saved as champion", False)

    def _show_changes(self, r: RunRow) -> None:
        assert r.folder is not None
        try:
            ch = [ConfigChange.from_dict(c) for c in json.loads((r.folder / "changes.json").read_text(encoding="utf-8"))]
        except Exception:
            ch = []
        self.changes_requested.emit(ch)
        text = "\n".join(f"Generation {c.gen}: {c.label()}" for c in ch) or "No changes."
        QMessageBox.information(self, f"Changes — {r.name}", text)
