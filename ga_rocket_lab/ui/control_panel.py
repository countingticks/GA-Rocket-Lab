"""Train settings panel (SPEC 6.5): collapsible groups, Basic/Advanced switch, validation, tweak highlighting."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMenu, QPushButton, QScrollArea, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from ..config import ALGORITHM_LABELS, ALGORITHMS, Config, is_tweakable
from ..ga.crossover import CROSSOVER
from ..ga.mutation import MUTATION
from ..ga.selection import SELECTION
from ..nn.mlp import MLP
from ..paths import presets_dir
from . import theme

MODE_EDIT, MODE_LOCKED, MODE_TWEAK = "edit", "locked", "tweak"


class CollapsibleGroup(QWidget):
    toggled = Signal(bool)

    def __init__(self, title: str, collapsed: bool = False):
        super().__init__()
        self.title = title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(2)
        self.button = QToolButton()
        self.button.setText(title.replace("&", "&&"))
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setSizePolicy(self.button.sizePolicy().horizontalPolicy(), self.button.sizePolicy().verticalPolicy())
        self.button.setStyleSheet(
            f"QToolButton {{ border: none; border-bottom: 1px solid {theme.BORDER}; padding: 4px 2px; "
            f"font-weight: bold; text-align: left; }}")
        self.button.setSizePolicy(self.sizePolicy().horizontalPolicy(), self.button.sizePolicy().verticalPolicy())
        lay.addWidget(self.button)
        self.note = QLabel("")
        self.note.setStyleSheet(f"color: {theme.MUTED}; font-size: 9pt;")
        self.note.hide()
        lay.addWidget(self.note)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(8, 4, 4, 4)
        self.form.setHorizontalSpacing(8)
        self.form.setVerticalSpacing(4)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        lay.addWidget(self.body)
        self.button.toggled.connect(self._on_toggle)
        self.set_collapsed(collapsed)

    def _on_toggle(self, open_: bool) -> None:
        self.body.setVisible(open_)
        self.button.setText(("▾ " if open_ else "▸ ") + self.title.replace("&", "&&"))
        self.toggled.emit(not open_)

    def set_collapsed(self, collapsed: bool) -> None:
        self.button.setChecked(not collapsed)
        self._on_toggle(not collapsed)

    @property
    def collapsed(self) -> bool:
        return not self.button.isChecked()


@dataclass
class Field:
    key: str
    label: QLabel
    widget: QWidget
    get: Callable[[], Any]
    set: Callable[[Any], None]
    group: CollapsibleGroup
    adv: bool = False
    tweak: bool = False
    visible_fn: Callable[["ControlPanel"], bool] | None = None
    editable: bool = True

    def set_visible(self, v: bool) -> None:
        self.group.form.setRowVisible(self.widget, v)


class OptionalSpin(QWidget):
    """Checkbox + spin box; value is None while unchecked."""

    changed = Signal()

    def __init__(self, lo: float, hi: float, default: float, step: float, decimals: int, is_int: bool):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.check = QCheckBox()
        self.spin: QSpinBox | QDoubleSpinBox = QSpinBox() if is_int else QDoubleSpinBox()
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

    def setEnabled(self, en: bool) -> None:  # noqa: N802
        self.check.setEnabled(en)
        self.spin.setEnabled(en and self.check.isChecked())


class ControlPanel(QWidget):
    config_edited = Signal()  # any widget changed
    advanced_changed = Signal(bool)
    request_preset = Signal(str)
    request_defaults = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, Field] = {}
        self.groups: dict[str, CollapsibleGroup] = {}
        self.advanced = False
        self.mode = MODE_EDIT
        self._reference: Config | None = None
        self._extra = Config()  # carries values not editable here (problem.name, problem.dim, version)
        self._loading = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        head = QHBoxLayout()
        title = QLabel("SETTINGS")
        title.setStyleSheet("font-weight: bold;")
        head.addWidget(title)
        head.addStretch()
        self.adv_check = QCheckBox("Advanced")
        self.adv_check.setToolTip("Show the advanced settings (schedules, evaluation protocol, network details).")
        self.adv_check.toggled.connect(self._on_advanced)
        head.addWidget(self.adv_check)
        root.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget()
        self.vbox = QVBoxLayout(holder)
        self.vbox.setContentsMargins(0, 0, 4, 0)
        self.vbox.setSpacing(2)
        scroll.setWidget(holder)
        root.addWidget(scroll, 1)

        self._build()
        self.vbox.addStretch()

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(f"color: {theme.BAD};")
        self.error_label.hide()
        root.addWidget(self.error_label)
        foot = QHBoxLayout()
        self.defaults_btn = QPushButton("Restore defaults")
        self.defaults_btn.clicked.connect(self.request_defaults.emit)
        self.preset_btn = QPushButton("Load preset ▾")
        self.preset_btn.clicked.connect(self._show_presets)
        foot.addWidget(self.defaults_btn)
        foot.addWidget(self.preset_btn)
        root.addLayout(foot)

        self.set_config(Config())

    # ---- construction -------------------------------------------------------------------------
    def _group(self, name: str, collapsed: bool = False) -> CollapsibleGroup:
        g = CollapsibleGroup(name, collapsed)
        self.groups[name] = g
        self.vbox.addWidget(g)
        return g

    def _add(self, group: CollapsibleGroup, key: str, label: str, widget: QWidget, get, set_, signal, tip: str,
             adv: bool = False, tweak: bool | None = None, visible_fn=None) -> Field:
        lab = QLabel(label)
        lab.setToolTip(tip)
        widget.setToolTip(tip)
        group.form.addRow(lab, widget)
        f = Field(key, lab, widget, get, set_, group, adv, is_tweakable(key) if tweak is None else tweak, visible_fn)
        self.fields[key] = f
        signal.connect(lambda *_: self._on_edit())
        return f

    def _spin(self, group, key, label, lo, hi, tip, adv=False, step=1, visible_fn=None, decimals=2, is_int=None) -> Field:
        is_int = isinstance(step, int) and decimals == 2 and isinstance(lo, int) if is_int is None else is_int
        w: QSpinBox | QDoubleSpinBox
        if is_int:
            w = QSpinBox()
            w.setRange(int(lo), int(hi))
            w.setSingleStep(int(step))
        else:
            w = QDoubleSpinBox()
            w.setDecimals(decimals)
            w.setRange(lo, hi)
            w.setSingleStep(step)
        w.setKeyboardTracking(False)
        w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return self._add(group, key, label, w, lambda: (int(w.value()) if is_int else float(w.value())), w.setValue,
                         w.valueChanged, tip, adv, visible_fn=visible_fn)

    def _combo(self, group, key, label, items: list[tuple[str, str]], tip, adv=False) -> Field:
        w = QComboBox()
        for k, text in items:
            w.addItem(text, k)
        return self._add(group, key, label, w, lambda: w.currentData(),
                         lambda v: w.setCurrentIndex(max(0, w.findData(v))), w.currentIndexChanged, tip, adv)

    def _check(self, group, key, label, tip, adv=False) -> Field:
        w = QCheckBox()
        return self._add(group, key, label, w, w.isChecked, lambda v: w.setChecked(bool(v)), w.toggled, tip, adv)

    def _opt(self, group, key, label, lo, hi, default, step, decimals, is_int, tip, adv=False) -> Field:
        w = OptionalSpin(lo, hi, default, step, decimals, is_int)
        return self._add(group, key, label, w, w.value, w.set_value, w.changed, tip, adv)

    def _build(self) -> None:
        g = self._group("Problem")
        self._combo(g, "algorithm", "Algorithm", [(a, ALGORITHM_LABELS[a]) for a in ALGORITHMS],
                    "Genetic Algorithm, or one of the two baselines used to judge it (same evaluation budget).")
        seed_w = QWidget()
        sl = QHBoxLayout(seed_w)
        sl.setContentsMargins(0, 0, 0, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        self.seed_spin.setKeyboardTracking(False)
        dice = QToolButton()
        dice.setText("🎲")
        dice.setToolTip("Pick a random seed.")
        dice.clicked.connect(lambda: self.seed_spin.setValue(random.randint(0, 2_147_483_647)))
        sl.addWidget(self.seed_spin, 1)
        sl.addWidget(dice)
        self.seed_dice = dice
        self._add(g, "seed", "Seed", seed_w, lambda: int(self.seed_spin.value()), self.seed_spin.setValue,
                  self.seed_spin.valueChanged, "Random seed: the same configuration and seed reproduce the same run.")
        name = QLineEdit()
        name.setPlaceholderText("auto")
        self._add(g, "name", "Run name", name, name.text, name.setText, name.textChanged,
                  "Optional name for the run; empty means an automatic name from the settings.")

        g = self._group("Population")
        self._spin(g, "population_size", "Population size", 4, 500, "Number of rockets (individuals) per generation.")
        self._spin(g, "max_generations", "Max generations", 1, 5000, "The run ends after this many generations.")

        g = self._group("Selection")
        self._combo(g, "selection.method", "Method", [(k, v.label) for k, v in SELECTION.items()],
                    "How parents are chosen. Higher pressure converges faster but loses diversity.")
        self._spin(g, "selection.k", "k", 2, 10, SELECTION["tournament"].params[0].tooltip,
                   visible_fn=lambda p: p._val("selection.method") == "tournament")
        self._spin(g, "selection.s", "s", 1.0, 2.0, SELECTION["rank"].params[0].tooltip, step=0.1, decimals=2,
                   visible_fn=lambda p: p._val("selection.method") == "rank")
        self._spin(g, "selection.tau", "τ", 0.1, 0.9, SELECTION["truncation"].params[0].tooltip, step=0.05,
                   visible_fn=lambda p: p._val("selection.method") == "truncation")

        g = self._group("Crossover")
        self._combo(g, "crossover.method", "Method", [(k, v.label) for k, v in CROSSOVER.items()],
                    "How two parents are combined into two children.")
        self._spin(g, "crossover.rate", "Rate", 0.0, 1.0, "Probability that a pair of parents is recombined (otherwise copied).",
                   step=0.05, visible_fn=lambda p: p._val("crossover.method") != "none")
        self._spin(g, "crossover.p_swap", "p_swap", 0.0, 1.0, CROSSOVER["uniform"].params[0].tooltip, step=0.05,
                   visible_fn=lambda p: p._val("crossover.method") == "uniform")
        self._spin(g, "crossover.alpha", "α", 0.0, 1.0, CROSSOVER["blx"].params[0].tooltip, step=0.05,
                   visible_fn=lambda p: p._val("crossover.method") == "blx")
        self._spin(g, "crossover.eta", "η", 1.0, 30.0, CROSSOVER["sbx"].params[0].tooltip, step=1.0,
                   visible_fn=lambda p: p._val("crossover.method") == "sbx")

        g = self._group("Mutation")
        self._combo(g, "mutation.method", "Method", [(k, v.label) for k, v in MUTATION.items()],
                    "How children are randomly perturbed after crossover.")
        self._spin(g, "mutation.rate", "Rate p_m", 0.0, 1.0, MUTATION["gaussian"].params[0].tooltip, step=0.01,
                   visible_fn=lambda p: p._val("mutation.method") != "none")
        self._spin(g, "mutation.sigma", "σ", 0.001, 2.0, MUTATION["gaussian"].params[1].tooltip, step=0.01, decimals=3,
                   visible_fn=lambda p: p._val("mutation.method") == "gaussian")
        self._combo(g, "mutation.schedule", "σ schedule", [("constant", "Constant"), ("linear", "Linear"),
                                                          ("exponential", "Exponential")],
                    "How σ changes over the generations: constant, linear decay to σ_min, or exponential decay.", adv=True)
        self._spin(g, "mutation.sigma_min", "σ_min", 0.0005, 2.0, "Lower bound of σ for the decay schedules.",
                   adv=True, step=0.005, decimals=4)
        self._spin(g, "mutation.gamma", "γ", 0.5, 1.0, "Per-generation decay factor of the exponential schedule.",
                   adv=True, step=0.005, decimals=3)
        self._opt(g, "mutation.clip", "Clip genes, w_max", 0.1, 100.0, 5.0, 0.5, 2, False,
                  "Limit every weight to [-w_max, w_max] after mutation.", adv=True)

        g = self._group("Elitism & stopping", collapsed=True)
        self._spin(g, "elitism", "Elites", 0, 250, "Number of best individuals copied unchanged into the next generation.")
        self._opt(g, "target_fitness", "Target fitness", -1000.0, 1000.0, 200.0, 10.0, 1, False,
                  "Stop when the validation score reaches this value.")
        self._opt(g, "stagnation_generations", "Stagnation stop", 5, 1000, 50, 5, 0, True,
                  "Stop when the best-ever score has not improved for this many generations.", adv=True)

        g = self._group("Evaluation", collapsed=True)
        self._spin(g, "evaluation.episodes_per_eval", "Episodes per eval", 1, 10,
                   "Terrains per evaluation; fitness is the average. More episodes = less luck, more cost.", adv=True)
        self._combo(g, "evaluation.seed_policy", "Seed policy", [("per_generation", "Per generation"), ("fixed", "Fixed")],
                    "Per generation: new terrains each generation. Fixed: the same terrains forever (easier to memorise).",
                    adv=True)
        self._spin(g, "evaluation.val_every", "Validate every", 1, 100, "Validate the best individual every N generations.", adv=True)
        self._spin(g, "evaluation.val_episodes", "Validation episodes", 1, 100, "Fresh terrains used by each validation.", adv=True)
        self._spin(g, "evaluation.final_episodes", "Final episodes", 10, 500, "Terrains used for the final score.", adv=True)

        g = self._group("Network", collapsed=True)
        hid = QLineEdit()
        self.hidden_edit = hid
        self._add(g, "network.hidden", "Hidden layers", hid, self._get_hidden, lambda v: hid.setText(",".join(map(str, v))),
                  hid.textChanged, "Neurons per hidden layer, e.g. 16 or 16,8 (1-3 layers, 1-64 neurons each).")
        self._combo(g, "network.activation", "Activation", [("tanh", "tanh"), ("relu", "relu")],
                    "Activation function of the hidden layers.")
        self._spin(g, "network.init_scale", "Init scale", 0.01, 3.0, "Standard deviation of the initial random weights.",
                   adv=True, step=0.05)
        self.genes_label = QLabel("212")
        self.genes_label.setToolTip("Number of genes (weights and biases) of one individual.")
        lab = QLabel("Genes")
        g.form.addRow(lab, self.genes_label)
        self.genes_row = (lab, self.genes_label)

        g = self._group("Environment", collapsed=True)
        grav = QWidget()
        gl = QHBoxLayout(grav)
        gl.setContentsMargins(0, 0, 0, 0)
        self.grav_slider = QSlider(Qt.Orientation.Horizontal)
        self.grav_slider.setRange(-1199, -1)
        self.grav_spin = QDoubleSpinBox()
        self.grav_spin.setRange(-11.99, -0.01)
        self.grav_spin.setDecimals(2)
        self.grav_spin.setSingleStep(0.5)
        self.grav_spin.setKeyboardTracking(False)
        self.grav_slider.valueChanged.connect(lambda v: self.grav_spin.setValue(v / 100.0))
        self.grav_spin.valueChanged.connect(lambda v: self.grav_slider.setValue(int(round(v * 100))))
        gl.addWidget(self.grav_slider, 1)
        gl.addWidget(self.grav_spin)
        self._add(g, "problem.gravity", "Gravity", grav, lambda: float(self.grav_spin.value()), self.grav_spin.setValue,
                  self.grav_spin.valueChanged, "Gravitational acceleration of the moon (default -10).")
        self._check(g, "problem.enable_wind", "Wind", "Enable wind and turbulence (changes every terrain's flight).")
        self._spin(g, "problem.wind_power", "Wind power", 0.0, 20.0, "Maximum wind force.", step=0.5, decimals=1,
                   visible_fn=lambda p: bool(p._val("problem.enable_wind")))
        self._spin(g, "problem.turbulence_power", "Turbulence", 0.0, 2.0, "Maximum rotational wind force.", step=0.1,
                   decimals=2, visible_fn=lambda p: bool(p._val("problem.enable_wind")))

        for key in ("selection.method", "crossover.method", "mutation.method", "algorithm", "network.hidden",
                    "problem.enable_wind", "population_size"):
            self.fields[key].widget  # noqa: B018 - handlers run through _on_edit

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

    def _refresh(self) -> None:
        if not hasattr(self, "error_label"):
            return
        cfg = self.config()
        p = cfg.population_size
        el = self.fields["elitism"].widget
        assert isinstance(el, QSpinBox)
        el.setMaximum(max(0, p // 2))
        self.genes_label.setText(str(MLP.count_genes([8, *self._safe_hidden(), 4])))
        baseline = cfg.algorithm != "ga"
        ref_d = self._reference.to_dict() if self._reference is not None else None
        cur_d = cfg.to_dict()
        for key, f in self.fields.items():
            visible = (not f.adv or self.advanced) and (f.visible_fn is None or f.visible_fn(self))
            f.set_visible(visible)
            enabled = True
            if self.mode == MODE_LOCKED:
                enabled = False
            elif self.mode == MODE_TWEAK:
                enabled = f.tweak
            if baseline and (key.startswith(("selection.", "crossover.")) or key == "elitism"):
                enabled = False
            f.widget.setEnabled(enabled)
            f.label.setEnabled(enabled)
            style = ""
            if key == "network.hidden" and self.field_errors():
                style = f"border: 1px solid {theme.BAD};"
            elif self.mode == MODE_TWEAK and f.tweak and ref_d is not None and enabled:
                a, b = _dig(cur_d, key), _dig(ref_d, key)
                if a != b:
                    style = f"border: 1px solid {theme.WARN};"
            _style(f.widget, style)
        self.seed_dice.setEnabled(self.mode == MODE_EDIT)
        self.genes_row[0].setVisible(True)
        for name in ("Selection", "Crossover"):
            g = self.groups[name]
            g.note.setText("Not used by Hill Climbing / Random Search" if baseline else "")
            g.note.setVisible(baseline)
        self.groups["Elitism & stopping"].note.setText("Elites are not used by Hill Climbing / Random Search" if baseline else "")
        self.groups["Elitism & stopping"].note.setVisible(baseline)
        errs = self.errors()
        self.error_label.setText("\n".join(errs))
        self.error_label.setVisible(bool(errs))
        self.defaults_btn.setEnabled(self.mode == MODE_EDIT)
        self.preset_btn.setEnabled(self.mode == MODE_EDIT)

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

    def _show_presets(self) -> None:
        menu = QMenu(self)
        for p in sorted(presets_dir().glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "population_size" in d and "variants" not in d and d.get("problem", {}).get("name", "lunar_lander") == "lunar_lander":
                a = menu.addAction(p.stem)
                a.triggered.connect(lambda _=False, path=str(p): self.request_preset.emit(path))
        if menu.isEmpty():
            menu.addAction("(no presets)").setEnabled(False)
        menu.exec(self.preset_btn.mapToGlobal(self.preset_btn.rect().bottomLeft()))


def _dig(d: dict, key: str):
    for p in key.split("."):
        d = d[p]
    return d


def _style(w: QWidget, css: str) -> None:
    if w.property("_css") != css:
        w.setProperty("_css", css)
        w.setStyleSheet(css and f"{type(w).__name__} {{ {css} }}")
