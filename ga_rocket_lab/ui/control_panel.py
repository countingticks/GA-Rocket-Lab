"""Settings panel (UI_SPEC §4): the content of the Settings drawer.

Groups separated by hairlines, 120 px labels, borderless spin boxes. Three modes: edit (Idle), tweak (Paused: only
the tweakable groups, changed values highlighted with the old value struck through) and locked (Running: every field
is read-only text, not disabled).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from ..config import ALGORITHM_LABELS, ALGORITHMS, Config, is_tweakable
from ..ga.crossover import CROSSOVER
from ..ga.mutation import MUTATION
from ..ga.selection import SELECTION
from ..nn.mlp import MLP
from ..paths import presets_dir
from . import theme
from .widgets import CheckBox, Combo, DSpin, Spin, StepSlider, button, steps_text, divider, label, make_menu

MODE_EDIT, MODE_LOCKED, MODE_TWEAK = "edit", "locked", "tweak"


class _ClickableRow(QWidget):
    clicked = Signal()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class Group(QWidget):
    """Title + optional meta text; a collapsed group is a single line with a mono summary on the right."""

    toggled = Signal(bool)  # collapsed

    def __init__(self, title: str, collapsed: bool = False, first: bool = False) -> None:
        super().__init__()
        self.title = title
        self._collapsed = collapsed
        self._meta = ""
        self._summary = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.top = divider()
        self.top.setVisible(not first)
        lay.addWidget(self.top)
        self.header = _ClickableRow()
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(0, 22, 0, 10)
        self.title_lab = label(title, "group")
        self.meta_lab = label("", "meta")
        hl.addWidget(self.title_lab)
        hl.addStretch()
        hl.addWidget(self.meta_lab)
        lay.addWidget(self.header)
        self.body = QWidget()
        self.rows = QVBoxLayout(self.body)
        self.rows.setContentsMargins(12, 0, 0, 10)
        self.rows.setSpacing(4)
        lay.addWidget(self.body)
        self.header.clicked.connect(lambda: self.set_collapsed(not self._collapsed, user=True))
        self._apply()

    def set_collapsed(self, c: bool, user: bool = False) -> None:
        if c == self._collapsed:
            return
        self._collapsed = c
        self._apply()
        if user:
            self.toggled.emit(c)

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    def set_meta(self, text: str) -> None:
        self._meta = text
        self._apply()

    def set_summary(self, text: str) -> None:
        self._summary = text
        self._apply()

    def _apply(self) -> None:
        self.body.setVisible(not self._collapsed)
        c = "true" if self._collapsed else "false"
        theme.set_variant(self.title_lab, "closed", c)
        theme.set_variant(self.meta_lab, "closed", c)
        self.meta_lab.setText(self._summary if self._collapsed else self._meta)
        self.header.layout().setContentsMargins(0, 22, 0, 10 if not self._collapsed else 8)


@dataclass
class Field:
    key: str
    label: QLabel
    widget: QWidget
    target: QWidget  # the widget that carries the locked / changed properties
    get: Callable[[], Any]
    set: Callable[[Any], None]
    group: Group
    row: QWidget
    adv: bool = False
    tweak: bool = False
    visible_fn: Callable[["ControlPanel"], bool] | None = None
    pair: bool = False
    was: QLabel | None = None

    def set_visible(self, v: bool) -> None:
        if not self.pair:
            self.row.setVisible(v)


class OptionalSpin(QWidget):
    """Switch + number; the value is None while the switch is off."""

    changed = Signal()

    def __init__(self, lo: float, hi: float, default: float, step: float, decimals: int, is_int: bool):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.check = CheckBox("switch")
        self.spin: Spin | DSpin = Spin() if is_int else DSpin()
        if not is_int:
            self.spin.setDecimals(decimals)  # type: ignore[union-attr]
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setValue(default)
        self.spin.setEnabled(False)
        self.is_int = is_int
        lay.addWidget(self.check)
        lay.addWidget(self.spin, 1)
        self.check.toggled.connect(self.spin.setEnabled)
        self.check.toggled.connect(lambda *_: self.changed.emit())
        self.spin.valueChanged.connect(lambda *_: self.changed.emit())

    def value(self):
        if not self.check.isChecked():
            return None
        return int(self.spin.value()) if self.is_int else float(self.spin.value())

    def set_value(self, v) -> None:
        self.check.setChecked(v is not None)
        if v is not None:
            self.spin.setValue(v)


def _fmt_for(f: Field, v: Any) -> str:
    w = f.widget
    if isinstance(w, OptionalSpin):
        return "Off" if v is None else w.spin.textFromValue(v) if w.is_int else w.spin.textFromValue(v)
    if isinstance(w, StepSlider):
        return steps_text(int(v))
    if isinstance(w, (Spin, DSpin)):
        return w.textFromValue(v)
    if isinstance(w, Combo):
        i = w.findData(v)
        return w.itemText(i) if i >= 0 else str(v)
    if isinstance(w, CheckBox):
        return "On" if v else "Off"
    if isinstance(v, (tuple, list)):
        return ",".join(map(str, v))
    return str(v)


class ControlPanel(QWidget):
    config_edited = Signal()  # any widget changed
    advanced_changed = Signal(bool)
    request_preset = Signal(str)
    request_defaults = Signal()
    request_save = Signal()
    request_load = Signal()
    close_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, Field] = {}
        self.groups: dict[str, Group] = {}
        self.advanced = False
        self.mode = MODE_EDIT
        self._reference: Config | None = None
        self._extra = Config()  # carries values not editable here (problem.name, problem.dim, version)
        self._loading = False
        self._locked_all = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(20, 14, 14, 4)
        head.addWidget(label("Settings", "title"))
        head.addStretch()
        self.close_btn = button("Close", "ghost", small=True)
        self.close_btn.clicked.connect(self.close_requested.emit)
        head.addWidget(self.close_btn)
        root.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget()
        holder.setObjectName("Page")
        holder.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.vbox = QVBoxLayout(holder)
        self.vbox.setContentsMargins(20, 0, 20, 8)
        self.vbox.setSpacing(0)
        scroll.setWidget(holder)
        self.scroll = scroll
        root.addWidget(scroll, 1)

        self._build()
        self.locked_line = QWidget()
        ll = QVBoxLayout(self.locked_line)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        ll.addWidget(divider())
        row = QHBoxLayout()
        row.setContentsMargins(0, 22, 0, 10)
        t = label("Run, network, environment", "group")
        theme.set_variant(t, "closed", "true")
        m = label("locked while training", "meta")
        theme.set_variant(m, "closed", "true")
        row.addWidget(t)
        row.addStretch()
        row.addWidget(m)
        ll.addLayout(row)
        self.vbox.addWidget(self.locked_line)
        self.error_label = label("", "error", wrap=True)
        self.error_label.hide()
        self.vbox.addSpacing(6)
        self.vbox.addWidget(self.error_label)
        self.vbox.addStretch()

        self.foot = QFrame()
        self.foot.setObjectName("DrawerFoot")
        self.foot.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QHBoxLayout(self.foot)
        fl.setContentsMargins(20, 12, 14, 12)
        fl.setSpacing(10)
        self.adv_check = CheckBox("switch")
        self.adv_check.setToolTip("Show the advanced settings (schedules, evaluation protocol, network details).")
        self.adv_check.toggled.connect(self._on_advanced)
        self.adv_label = label("Advanced", "label")
        self.notice = label("", "notice")
        self.discard_btn = button("Discard", "ghost", small=True, tip="Put the changed values back")
        self.discard_btn.clicked.connect(self.discard)
        self.preset_btn = button("Presets", "ghost", small=True)
        self.preset_btn.clicked.connect(self._show_presets)
        for wdg in (self.adv_check, self.adv_label, self.notice):
            fl.addWidget(wdg)
        fl.addStretch()
        fl.addWidget(self.discard_btn)
        fl.addWidget(self.preset_btn)
        root.addWidget(self.foot)

        self.set_config(Config())

    # ---- construction -------------------------------------------------------------------------
    def _group(self, name: str, collapsed: bool = False) -> Group:
        g = Group(name, collapsed, first=not self.groups)
        self.groups[name] = g
        self.vbox.addWidget(g)
        return g

    def _add(self, group: Group, key: str, lab: str, widget: QWidget, get, set_, signal, tip: str, adv: bool = False,
             tweak: bool | None = None, visible_fn=None, target: QWidget | None = None,
             pair_with: Field | None = None) -> Field:
        l = label(lab, "label")
        l.setFixedWidth(120)
        l.setToolTip(tip)
        widget.setToolTip(tip)
        if pair_with is None:
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(10)
            hl.addWidget(l)
            hl.addWidget(widget, 1)
            group.rows.addWidget(row)
            pair = False
        else:
            row = pair_with.row
            pair_with.pair = True
            row.layout().addSpacing(0)
            row.layout().addWidget(widget, 1)
            l.hide()
            pair = True
        f = Field(key, l, widget, target or widget, get, set_, group, row, adv,
                  is_tweakable(key) if tweak is None else tweak, visible_fn, pair)
        self.fields[key] = f
        signal.connect(lambda *_: self._on_edit())
        return f

    def _spin(self, group, key, lab, lo, hi, tip, adv=False, step=1, visible_fn=None, decimals=2, is_int=None,
              suffix: str = "", pair_with: Field | None = None) -> Field:
        is_int = isinstance(step, int) and decimals == 2 and isinstance(lo, int) if is_int is None else is_int
        w: Spin | DSpin
        if is_int:
            w = Spin()
            w.setRange(int(lo), int(hi))
            w.setSingleStep(int(step))
        else:
            w = DSpin()
            w.setDecimals(decimals)
            w.setRange(lo, hi)
            w.setSingleStep(step)
        if suffix:
            w.setSuffix(suffix)
        return self._add(group, key, lab, w, lambda: (int(w.value()) if is_int else float(w.value())), w.setValue,
                         w.valueChanged, tip, adv, visible_fn=visible_fn, pair_with=pair_with)

    def _combo(self, group, key, lab, items: list[tuple[str, str]], tip, adv=False, visible_fn=None) -> Field:
        w = Combo()
        for k, text in items:
            w.addItem(text, k)
        return self._add(group, key, lab, w, lambda: w.currentData(),
                         lambda v: w.setCurrentIndex(max(0, w.findData(v))), w.currentIndexChanged, tip, adv,
                         visible_fn=visible_fn)

    def _check(self, group, key, lab, tip, adv=False) -> Field:
        w = CheckBox("switch")
        row_w = QWidget()
        hl = QHBoxLayout(row_w)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addStretch()
        hl.addWidget(w)
        return self._add(group, key, lab, row_w, w.isChecked, lambda v: w.setChecked(bool(v)), w.toggled, tip, adv,
                         target=w)

    def _opt(self, group, key, lab, lo, hi, default, step, decimals, is_int, tip, adv=False, visible_fn=None) -> Field:
        w = OptionalSpin(lo, hi, default, step, decimals, is_int)
        return self._add(group, key, lab, w, w.value, w.set_value, w.changed, tip, adv, target=w.spin,
                         visible_fn=visible_fn)

    def _build(self) -> None:
        g = self._group("Run")
        self._combo(g, "algorithm", "Algorithm", [(a, ALGORITHM_LABELS[a]) for a in ALGORITHMS],
                    "Genetic Algorithm, or one of the two baselines used to judge it (same evaluation budget).")
        pop = self._spin(g, "population_size", "Population", 4, 500, "Number of rockets (individuals) per generation.")
        self._spin(g, "max_generations", "", 1, 5000, "The run ends after this many generations.", suffix=" gens",
                   pair_with=pop)
        self.seed_spin = Spin()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.lineEdit().setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.seed_spin.lineEdit().customContextMenuRequested.connect(self._seed_menu)
        self._add(g, "seed", "Seed", self.seed_spin, lambda: int(self.seed_spin.value()), self.seed_spin.setValue,
                  self.seed_spin.valueChanged,
                  "Random seed: the same configuration and seed reproduce the same run. Right-click for a random one.")
        name = QLineEdit()
        name.setPlaceholderText("auto")
        name.setFixedHeight(34)
        self._add(g, "name", "Run name", name, name.text, name.setText, name.textChanged,
                  "Optional name for the run; empty means an automatic name from the settings.", adv=True)

        g = self._group("Selection")
        self._combo(g, "selection.method", "Method", [(k, v.label) for k, v in SELECTION.items()],
                    "How parents are chosen. Higher pressure converges faster but loses diversity.")
        self._spin(g, "selection.k", "Tournament size", 2, 10, "k — " + SELECTION["tournament"].params[0].tooltip,
                   visible_fn=lambda p: p._val("selection.method") == "tournament")
        self._spin(g, "selection.s", "Pressure", 1.0, 2.0, "s — " + SELECTION["rank"].params[0].tooltip, step=0.1,
                   decimals=2, visible_fn=lambda p: p._val("selection.method") == "rank")
        self._spin(g, "selection.tau", "Top share", 0.1, 0.9, "τ — " + SELECTION["truncation"].params[0].tooltip, step=0.05,
                   visible_fn=lambda p: p._val("selection.method") == "truncation")

        g = self._group("Crossover")
        self._combo(g, "crossover.method", "Method", [(k, v.label) for k, v in CROSSOVER.items()],
                    "How two parents are combined into two children.")
        self._spin(g, "crossover.rate", "Rate", 0.0, 1.0, "Probability that a pair of parents is recombined (otherwise copied).",
                   step=0.05, visible_fn=lambda p: p._val("crossover.method") != "none")
        self._spin(g, "crossover.p_swap", "Swap chance", 0.0, 1.0, "p_swap — " + CROSSOVER["uniform"].params[0].tooltip,
                   step=0.05, visible_fn=lambda p: p._val("crossover.method") == "uniform")
        self._spin(g, "crossover.alpha", "Spread α", 0.0, 1.0, "α — " + CROSSOVER["blx"].params[0].tooltip, step=0.05,
                   visible_fn=lambda p: p._val("crossover.method") == "blx")
        self._spin(g, "crossover.eta", "Sharpness η", 1.0, 30.0, "η — " + CROSSOVER["sbx"].params[0].tooltip, step=1.0,
                   visible_fn=lambda p: p._val("crossover.method") == "sbx")

        g = self._group("Mutation")
        self._combo(g, "mutation.method", "Method", [(k, v.label) for k, v in MUTATION.items()],
                    "How children are randomly perturbed after crossover.")
        self._spin(g, "mutation.rate", "Rate", 0.0, 1.0, "p_m — " + MUTATION["gaussian"].params[0].tooltip, step=0.01,
                   visible_fn=lambda p: p._val("mutation.method") != "none")
        self._spin(g, "mutation.sigma", "Strength σ", 0.001, 2.0, "σ — " + MUTATION["gaussian"].params[1].tooltip, step=0.01,
                   decimals=3, visible_fn=lambda p: p._val("mutation.method") == "gaussian")
        sched = lambda *names: (lambda p: p._val("mutation.schedule") in names)  # noqa: E731
        self._combo(g, "mutation.schedule", "σ schedule", [("constant", "Constant"), ("linear", "Linear"),
                                                          ("exponential", "Exponential"),
                                                          ("self_adaptive", "Self-adaptive"), ("one_fifth", "1/5 success rule")],
                    "How σ changes: constant; linear or exponential decay to σ_min; self-adaptive (every individual evolves "
                    "its own σ); 1/5 success rule (one global σ, grown or shrunk from the success rate of the offspring).",
                    adv=True)
        self._spin(g, "mutation.sigma_min", "σ min", 0.0005, 2.0, "σ_min — lower bound of σ for the decay and adaptive schedules.",
                   adv=True, step=0.005, decimals=4, visible_fn=lambda p: p._val("mutation.schedule") != "constant")
        self._spin(g, "mutation.gamma", "Decay γ", 0.5, 1.0, "γ — per-generation decay factor of the exponential schedule.",
                   adv=True, step=0.005, decimals=3, visible_fn=sched("exponential"))
        self._spin(g, "mutation.sigma_max", "σ max", 0.01, 5.0, "σ_max — upper bound of σ for the adaptive schedules.",
                   adv=True, step=0.05, decimals=2, visible_fn=sched("self_adaptive", "one_fifth"))
        self._spin(g, "mutation.tau", "Learning rate τ", 0.0, 2.0,
                   "τ — σ' = σ·exp(τ·N(0,1)). 0 = automatic, 1/√n for n genes.", adv=True, step=0.01, decimals=3,
                   visible_fn=sched("self_adaptive"))
        self._spin(g, "mutation.adapt_every", "Adapt every", 1, 100, "Generations between two σ updates of the 1/5 rule.",
                   adv=True, step=1, visible_fn=sched("one_fifth"))
        self._spin(g, "mutation.c", "Factor c", 0.5, 0.99, "c — σ is divided by c when more than 1/5 of the offspring beat "
                   "their parent, multiplied by c otherwise.", adv=True, step=0.01, decimals=2, visible_fn=sched("one_fifth"))
        self._opt(g, "mutation.clip", "Clip genes", 0.1, 100.0, 5.0, 0.5, 2, False,
                  "Limit every weight to [-w_max, w_max] after mutation.", adv=True)

        g = self._group("Elitism")
        self._spin(g, "elitism", "Elites", 0, 250, "Number of best individuals copied unchanged into the next generation.")
        self._opt(g, "target_fitness", "Target fitness", -1000.0, 1000.0, 200.0, 10.0, 1, False,
                  "Stop when the validation score reaches this value.", adv=True)
        self._opt(g, "stagnation_generations", "Stagnation stop", 5, 1000, 50, 5, 0, True,
                  "Stop when the best-ever score has not improved for this many generations.", adv=True)

        on = lambda p: bool(p._val("restart.enabled"))  # noqa: E731
        self._check(g, "restart.enabled", "Restart on stagnation",
                    "Partial restart: when the best validation score has not improved for 'patience' generations, keep the "
                    "best few individuals and re-initialise the rest. Different from 'Stagnation stop', which ends the run.",
                    adv=True)
        self._spin(g, "restart.patience", "Patience", 5, 1000, "Generations without improvement of the best validation "
                   "score before a restart.", adv=True, step=5, visible_fn=on)
        self._spin(g, "restart.keep", "Keep best", 1, 250, "Number of best individuals that survive a restart "
                   "(at least the elites are always kept).", adv=True, visible_fn=on)
        self._opt(g, "restart.min_gap", "Cool-down", 1, 1000, 30, 5, 0, True,
                  "Minimum generations between two restarts. Off = same as patience.", adv=True, visible_fn=on)

        g = self._group("Islands", collapsed=True)
        multi = lambda p: (p._val("islands.count") or 1) > 1  # noqa: E731
        self._spin(g, "islands.count", "Islands", 1, 8,
                   "Number of islands (sub-populations). 1 = one ordinary population. The total population is split evenly; "
                   "selection, crossover, mutation, elites and restart act inside each island.", adv=True)
        self._spin(g, "islands.migration_interval", "Migrate every", 1, 100000,
                   "Generations between two migrations. Very small = almost one population; never = independent runs.",
                   adv=True, visible_fn=multi)
        self._spin(g, "islands.migrants", "Migrants", 1, 125,
                   "Best individuals each island sends to its neighbour; they replace the neighbour's worst.",
                   adv=True, visible_fn=multi)
        self._combo(g, "islands.topology", "Topology", [("ring", "Ring"), ("random", "Random cycle")],
                    "Ring: island i sends to island i+1. Random cycle: a new random ring at every migration.",
                    adv=True, visible_fn=multi)

        g = self._group("Network", collapsed=True)
        hid = QLineEdit()
        hid.setFixedHeight(34)
        hid.setAlignment(Qt.AlignmentFlag.AlignRight)
        hid.setProperty("mono", "true")
        self.hidden_edit = hid
        self._add(g, "network.hidden", "Hidden layers", hid, self._get_hidden, lambda v: hid.setText(",".join(map(str, v))),
                  hid.textChanged, "Neurons per hidden layer, e.g. 16 or 16,8 (1-3 layers, 1-64 neurons each).")
        self.hidden_err = label("", "error", wrap=True)  # the message sits under the row while its border turns red
        self.hidden_err.hide()
        g.rows.addWidget(self.hidden_err)
        self._combo(g, "network.activation", "Activation", [("tanh", "tanh"), ("relu", "relu")],
                    "Activation function of the hidden layers.")
        self._spin(g, "network.init_scale", "Init scale", 0.01, 3.0, "Standard deviation of the initial random weights.",
                   adv=True, step=0.05)
        self.genes_label = label("212", "mono")
        self.genes_label.setToolTip("Number of genes (weights and biases) of one individual.")
        self.genes_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.genes_label.setProperty("tone", "")
        gl = label("Genes", "label")
        gl.setFixedWidth(120)
        row = QWidget()
        hl = QHBoxLayout(row)
        hl.setContentsMargins(0, 0, 12, 0)
        hl.addWidget(gl)
        hl.addWidget(self.genes_label, 1)
        g.rows.addWidget(row)

        g = self._group("Environment", collapsed=True)
        self._spin(g, "problem.gravity", "Gravity", -11.99, -0.01, "Gravitational acceleration of the moon (default -10).",
                   step=0.5, decimals=2, is_int=False)
        self._check(g, "problem.enable_wind", "Wind", "Enable wind and turbulence (changes every terrain's flight).")
        self._spin(g, "problem.wind_power", "Wind power", 0.0, 20.0, "Maximum wind force.", step=0.5, decimals=1,
                   visible_fn=lambda p: bool(p._val("problem.enable_wind")))
        self._spin(g, "problem.turbulence_power", "Turbulence", 0.0, 2.0, "Maximum rotational wind force.", step=0.1,
                   decimals=2, visible_fn=lambda p: bool(p._val("problem.enable_wind")))

        g = self._group("Evaluation", collapsed=True)
        self._spin(g, "evaluation.episodes_per_eval", "Terrains per evaluation", 1, 10,
                   "Terrains per evaluation; fitness is the average over them, and every rocket flies the same terrains. "
                   "More terrains = less luck, but each costs one episode per rocket. The view shows all of them one after another.", adv=True)
        self._combo(g, "evaluation.seed_policy", "Terrain policy", [("per_generation", "New each generation"), ("fixed", "Fixed")],
                    "Per generation: new terrains each generation. Fixed: the same terrains forever (easier to memorise).",
                    adv=True)
        self._check(g, "evaluation.reevaluate_elites", "Re-evaluate elites",
                    "On: elites are flown again on each generation's terrains (their score stays honest). Off: they keep "
                    "the score they won earlier and are not flown again (cheaper, but a lucky score never gets corrected). "
                    "Fixed after Start.", adv=True)
        self._spin(g, "evaluation.val_every", "Validate every", 1, 100, "Validate the best individual every N generations.", adv=True)
        self._spin(g, "evaluation.val_episodes", "Validation terrains", 1, 100, "Fresh terrains used by each validation.", adv=True)
        self._spin(g, "evaluation.final_episodes", "Final terrains", 10, 500, "Terrains used for the final score.", adv=True)
        import os

        self._combo(g, "evaluation.workers", "CPU workers",
                    [(0, "Auto")] + [(n, str(n)) for n in range(1, (os.cpu_count() or 2) + 1)],
                    "CPU cores used to simulate the rockets in Turbo mode and in headless training. Auto = all cores but one; "
                    "1 = a single core. The drawn speeds (1×, 4×, 16×) always use one core. The results are identical for "
                    "every choice; only the speed changes. Fixed after Start.", adv=True)
        sl = StepSlider()
        self._add(g, "evaluation.max_steps", "Max episode time", sl, sl.value, sl.set_value, sl.changed,
                  "Longest an episode may last (50 steps = 1 s). Shorter = faster generations, because hovering rockets "
                  "are cut off sooner (they end as time-out); too short stops slow, careful landings. Fixed after Start.",
                  adv=True, target=sl)
        self._check(g, "evaluation.require_on_pad", "Solved needs pad",
                    "A run counts as solved only if the rockets land on the pad, not just beside it (stricter than the "
                    "standard Gymnasium definition). Fixed after Start.", adv=True)
        self._spin(g, "evaluation.min_on_pad_rate", "Min on pad", 0.0, 1.0,
                   "Share of the final terrains that must end landed on the pad.", adv=True, step=0.05, decimals=2,
                   is_int=False, visible_fn=lambda p: bool(p._val("evaluation.require_on_pad")))
        self.evaluation_group = g

    # ---- reading / writing ---------------------------------------------------------------------
    def _val(self, key: str):
        f = self.fields[key]
        try:
            return f.get()
        except ValueError:
            return None

    def _get_hidden(self) -> tuple[int, ...]:
        txt = self.hidden_edit.text().strip()
        try:
            vals = tuple(int(x) for x in txt.replace(" ", "").split(",") if x != "")
        except ValueError:
            raise ValueError("Hidden layers must be integers separated by commas, e.g. 16 or 16,8.") from None
        if not 1 <= len(vals) <= 3 or any(not 1 <= v <= 64 for v in vals):
            raise ValueError("Use 1 to 3 hidden layers with 1 to 64 neurons each.")
        return vals

    def field_errors(self) -> list[str]:
        errs = []
        try:
            self._get_hidden()
        except ValueError as e:
            errs.append(str(e))
        return errs

    def config(self) -> Config:
        d = self._extra.to_dict()
        for key, f in self.fields.items():
            try:
                v = f.get()
            except ValueError:
                continue
            node = d
            parts = key.split(".")
            for p in parts[:-1]:
                node = node[p]
            node[parts[-1]] = list(v) if isinstance(v, tuple) else v
        return Config.from_dict(d)

    def set_config(self, cfg: Config) -> None:
        self._loading = True
        try:
            self._extra = cfg
            d = cfg.to_dict()
            for key, f in self.fields.items():
                node: Any = d
                for p in key.split("."):
                    node = node[p]
                f.set(tuple(node) if isinstance(node, list) else node)
        finally:
            self._loading = False
        self._refresh()

    def errors(self) -> list[str]:
        errs = self.field_errors()
        cfg = self.config()
        if cfg.problem.name != "lunar_lander":
            errs.append(f"This configuration is for '{cfg.problem.name}', which is CLI-only. The UI trains LunarLander.")
        errs += cfg.validate()
        seen, out = set(), []
        for e in errs:
            if e not in seen:
                seen.add(e)
                out.append(e)
        return out

    # ---- state ---------------------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._refresh()

    def set_reference(self, cfg: Config | None) -> None:
        self._reference = cfg
        self._refresh()

    def set_advanced(self, on: bool) -> None:
        self.adv_check.setChecked(on)

    def _on_advanced(self, on: bool) -> None:
        self.advanced = on
        self._refresh()
        self.advanced_changed.emit(on)

    def _on_edit(self) -> None:
        if self._loading:
            return
        self._refresh()
        self.config_edited.emit()

    def discard(self) -> None:
        if self._reference is not None:
            self.set_config(self._reference)
            self.config_edited.emit()

    def n_changes(self) -> int:
        if self._reference is None:
            return 0
        return len(self._reference.diff(self.config()))

    @staticmethod
    def _set_lock(f: Field, locked: bool) -> None:
        w = f.widget
        t = f.target
        if isinstance(w, OptionalSpin):
            w.check.set_locked(locked)
            w.spin.setReadOnly(locked)
            w.spin.setAlignment((Qt.AlignmentFlag.AlignLeft if locked else Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter)
        elif isinstance(w, StepSlider):
            w.set_locked(locked)
        elif isinstance(t, CheckBox):
            t.set_locked(locked)
        elif isinstance(t, Combo):
            t.set_locked(locked)
        elif isinstance(t, (Spin, DSpin)):
            t.setReadOnly(locked)
            t.setAlignment((Qt.AlignmentFlag.AlignLeft if locked else Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter)
        elif isinstance(t, QLineEdit):
            t.setReadOnly(locked)
            if t is not None and t.property("mono") == "true":
                t.setAlignment((Qt.AlignmentFlag.AlignLeft if locked else Qt.AlignmentFlag.AlignRight))
        theme.set_variant(t, "locked", "true" if locked else "false")

    def _set_changed(self, f: Field, changed: bool, old: Any = None) -> None:
        t = f.target
        theme.set_variant(t, "changed", "true" if changed else "false")
        if changed:
            if f.was is None:
                f.was = QLabel(t)
                f.was.setObjectName("WasValue")
                f.was.setTextFormat(Qt.TextFormat.RichText)
                f.was.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            f.was.setText(f"<s>{_fmt_for(f, old)}</s>")
            f.was.adjustSize()
            f.was.move(QPoint(10, max(0, (t.height() - f.was.height()) // 2)))
            f.was.show()
        elif f.was is not None:
            f.was.hide()

    def _summary(self, name: str, cfg: Config) -> str:
        if name == "Network":
            return " · ".join(str(n) for n in (8, *cfg.network.hidden, 4))
        if name == "Environment":
            pr = cfg.problem
            parts = [f"Wind {pr.wind_power:.1f}" if pr.enable_wind else "Calm"]
            if abs(pr.gravity + 10.0) > 1e-9:
                parts.append(f"g {pr.gravity:.1f}".replace("-", "−"))
            return " · ".join(parts)
        if name == "Islands":
            i = cfg.islands
            return f"{i.count} · every {i.migration_interval}" if i.count > 1 else "Off"
        if name == "Evaluation":
            e = cfg.evaluation
            return f"{e.episodes_per_eval} · {e.val_every} · {e.val_episodes}"
        return ""

    def _refresh(self) -> None:
        if not hasattr(self, "foot"):
            return
        cfg = self.config()
        p = cfg.population_size
        el = self.fields["elitism"].widget
        assert isinstance(el, Spin)
        el.setMaximum(max(0, p // 2))
        self.genes_label.setText(str(MLP.count_genes([8, *self._safe_hidden(), 4])))
        baseline = cfg.algorithm != "ga"
        ref_d = self._reference.to_dict() if self._reference is not None else None
        cur_d = cfg.to_dict()
        tweak = self.mode == MODE_TWEAK
        locked_mode = self.mode == MODE_LOCKED
        n_changed = 0
        tweak_groups = {"Selection", "Crossover", "Mutation", "Elitism"}
        for key, f in self.fields.items():
            visible = (not f.adv or self.advanced) and (f.visible_fn is None or f.visible_fn(self))
            f.set_visible(visible)
            lock = locked_mode or (tweak and not f.tweak)
            self._set_lock(f, lock)
            f.label.setEnabled(True)
            f.widget.setEnabled(True)
            if baseline and (key.startswith(("selection.", "crossover.")) or key == "elitism"):
                f.widget.setEnabled(False)
                f.label.setEnabled(False)
            changed = False
            if key == "network.hidden":
                theme.set_variant(f.target, "invalid", "true" if self.field_errors() else "false")
            if tweak and f.tweak and ref_d is not None:
                a, b = _dig(cur_d, key), _dig(ref_d, key)
                if a != b:
                    changed = True
                    n_changed += 1
                    self._set_changed(f, True, b if not isinstance(b, list) else tuple(b))
            if not changed:
                self._set_changed(f, False)
        for name, g in self.groups.items():
            if tweak:
                g.setVisible(name in tweak_groups)
                g.set_collapsed(False)
            else:
                g.setVisible(True)
            summary = self._summary(name, cfg)
            g.set_summary(summary)
            meta = ""
            if locked_mode:
                meta = "Locked while training" if self.mode_note == "training" else "Locked for this run"
            elif tweak and name == "Selection":
                meta = "Editable while paused"
            elif baseline and name in ("Selection", "Crossover", "Elitism"):
                meta = "Not used by this algorithm"
            g.set_meta(meta)
            if tweak:
                g.set_collapsed(False)
        self.groups["Evaluation"].setVisible(self.advanced and not tweak)
        self.groups["Islands"].setVisible(self.advanced and not tweak)
        first = True
        for g in self.groups.values():
            if g.isVisibleTo(self):
                g.top.setVisible(not first)
                first = False
        self.locked_line.setVisible(tweak)
        field_errs = self.field_errors()
        self.hidden_err.setText("\n".join(field_errs))
        self.hidden_err.setVisible(bool(field_errs))
        if field_errs and self.mode == MODE_EDIT:
            self.groups["Network"].set_collapsed(False)
        errs = [e for e in self.errors() if e not in field_errs]
        self.error_label.setText("\n".join(errs))
        self.error_label.setVisible(bool(errs) and self.mode == MODE_EDIT)
        # footer
        edit = self.mode == MODE_EDIT
        self.adv_check.setVisible(edit)
        self.adv_label.setVisible(edit)
        self.preset_btn.setVisible(edit)
        self.notice.setVisible(tweak and n_changed > 0)
        self.discard_btn.setVisible(tweak and n_changed > 0)
        self.notice.setText(f"{n_changed} change{'s' if n_changed != 1 else ''} apply when you resume")
        self.foot.setVisible(edit or (tweak and n_changed > 0))
        self._n_changed = n_changed

    mode_note = "training"  # set by the main window: "training" or "finished"
    _n_changed = 0

    def _safe_hidden(self) -> tuple[int, ...]:
        try:
            return self._get_hidden()
        except ValueError:
            return (16,)

    def has_unapplied_tweaks(self) -> bool:
        if self._reference is None:
            return False
        return bool(self._reference.diff(self.config()))

    # ---- persistence helpers ----------------------------------------------------------------------
    def collapsed_state(self) -> dict[str, bool]:
        return {name: g.collapsed for name, g in self.groups.items()}

    def restore_collapsed(self, state: dict[str, bool]) -> None:
        for name, c in state.items():
            if name in self.groups:
                self.groups[name].set_collapsed(bool(c))

    def _seed_menu(self, pos) -> None:
        m = make_menu(self)
        a = m.addAction("Randomize")
        a.setEnabled(self.mode == MODE_EDIT)
        if m.exec(self.seed_spin.lineEdit().mapToGlobal(pos)) is a:
            self.seed_spin.setValue(random.randint(0, 2_147_483_647))

    def _show_presets(self) -> None:
        menu = make_menu(self)
        files = sorted(presets_dir().glob("*.json")) + sorted((presets_dir() / "train").glob("*.json"))
        for p in files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "population_size" in d and "variants" not in d and d.get("problem", {}).get("name", "lunar_lander") == "lunar_lander":
                a = menu.addAction(p.stem)
                a.triggered.connect(lambda _=False, path=str(p): self.request_preset.emit(path))
        if menu.isEmpty():
            menu.addAction("(no presets)").setEnabled(False)
        menu.addSeparator()
        menu.addAction("Restore defaults", self.request_defaults.emit)
        menu.addAction("Save current as…", self.request_save.emit)
        menu.addAction("Load from file…", self.request_load.emit)
        menu.exec(self.preset_btn.mapToGlobal(self.preset_btn.rect().topRight() - QPoint(menu.sizeHint().width(), menu.sizeHint().height())))


def _dig(d: dict, key: str):
    for p in key.split("."):
        d = d[p]
    return d
