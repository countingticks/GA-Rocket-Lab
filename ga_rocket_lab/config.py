"""Run configuration: frozen dataclasses, JSON (de)serialisation, validation, tweakable keys (SPEC sections 3.10 and 12)."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

CONFIG_VERSION = 1

ALGORITHMS = ("ga", "hill_climbing", "random_search")
ALGORITHM_LABELS = {
    "ga": "Genetic Algorithm",
    "hill_climbing": "Hill Climbing (1+1)",
    "random_search": "Random Search",
}
PROBLEMS = ("lunar_lander", "cartpole", "rastrigin")
SELECTION_METHODS = ("roulette", "rank", "tournament", "truncation", "random")
CROSSOVER_METHODS = ("none", "one_point", "two_point", "uniform", "arithmetic", "blx", "sbx", "neuron")
MUTATION_METHODS = ("gaussian", "uniform_reset", "none")
SIGMA_SCHEDULES = ("constant", "linear", "exponential", "self_adaptive", "one_fifth")
ADAPTIVE_SCHEDULES = ("self_adaptive", "one_fifth")
SEED_POLICIES = ("per_generation", "fixed")
ACTIVATIONS = ("tanh", "relu")
TOPOLOGIES = ("ring", "random")
MIGRANT_POLICIES = ("best_replace_worst",)


@dataclass(frozen=True)
class ProblemCfg:
    name: str = "lunar_lander"
    gravity: float = -10.0
    enable_wind: bool = False
    wind_power: float = 15.0
    turbulence_power: float = 1.5
    dim: int = 10  # Rastrigin dimension (ignored by the other problems)


@dataclass(frozen=True)
class SelectionCfg:
    method: str = "tournament"
    k: int = 3
    s: float = 1.7
    tau: float = 0.3


@dataclass(frozen=True)
class CrossoverCfg:
    method: str = "uniform"
    rate: float = 0.8
    p_swap: float = 0.5
    alpha: float = 0.5
    eta: float = 15.0


@dataclass(frozen=True)
class MutationCfg:
    method: str = "gaussian"
    rate: float = 0.05
    sigma: float = 0.2
    schedule: str = "constant"
    sigma_min: float = 0.01
    gamma: float = 0.99
    clip: float | None = None  # w_max; None = no clipping
    # --- adaptive sigma (schedule "self_adaptive" / "one_fifth"); ignored by the other schedules -------------------
    sigma_max: float = 1.0  # upper clamp of sigma
    tau: float = 0.0  # self_adaptive learning rate; 0 = auto, 1/sqrt(n_genes)
    adapt_every: int = 5  # one_fifth: generations between two sigma updates
    c: float = 0.85  # one_fifth: sigma /= c when success > 1/5, sigma *= c otherwise


@dataclass(frozen=True)
class EvaluationCfg:
    episodes_per_eval: int = 1
    seed_policy: str = "per_generation"
    # GA elites carried into the next generation. True (the historical behaviour): they are simulated again with the
    # new generation's terrains, so their fitness is comparable with the children's. False: they keep the fitness
    # of the generation they were scored in and are not simulated (cheaper, but a lucky score is never corrected).
    reevaluate_elites: bool = True
    val_every: int = 5
    val_episodes: int = 20
    final_episodes: int = 100
    # "Solved" (LunarLander): mean return >= 200 AND this share of the final terrains ends LANDED on the pad.
    # Off = the standard Gymnasium definition (score only). A success criterion, not a training fitness.
    require_on_pad: bool = True
    min_on_pad_rate: float = 0.9
    # Episode length limit (LunarLander): 1000 = the Gymnasium default. Shorter episodes end hovering rockets sooner
    # (outcome TIMEOUT, the reward collected so far is kept), so each generation finishes faster.
    max_steps: int = 1000
    # CPU processes used to simulate the population when nothing is drawn (Turbo, headless CLI). 0 = auto
    # (cores - 1), 1 = serial. Results are bit-identical for every value; only the speed changes.
    workers: int = 0


@dataclass(frozen=True)
class RestartCfg:
    """Partial restart on stagnation (GA only). Off by default. Not the same as `stagnation_generations`, which STOPS the run."""
    enabled: bool = False
    patience: int = 30  # generations without improvement of the best validation score (best fitness if validation is too sparse)
    keep: int = 2  # best individuals kept; at least the elites are kept anyway
    min_gap: int | None = None  # cool-down in generations after a restart; None = patience


@dataclass(frozen=True)
class IslandsCfg:
    """Island model (coarse-grained parallel GA, GA only). `count` 1 = one panmictic population (the historical behaviour).

    `population_size` is the TOTAL: it is split over the islands as evenly as possible (the first `P mod count` islands get
    one extra individual). Elites, selection, crossover, mutation (also the adaptive sigma) and restart act per island.
    Every `migration_interval` generations each island sends copies of its `migrants` best individuals to a neighbour,
    where they replace that island's worst individuals.
    """
    count: int = 1
    migration_interval: int = 20
    migrants: int = 2  # per island and migration event
    topology: str = "ring"  # ring: island i -> i+1 (mod count); random: a new random cycle at every event
    migrant_policy: str = "best_replace_worst"


@dataclass(frozen=True)
class NetworkCfg:
    hidden: tuple[int, ...] = (16,)
    activation: str = "tanh"
    init_scale: float = 0.5


@dataclass(frozen=True)
class Config:
    version: int = CONFIG_VERSION
    name: str = ""
    problem: ProblemCfg = field(default_factory=ProblemCfg)
    algorithm: str = "ga"
    seed: int = 42
    population_size: int = 50
    max_generations: int = 200
    target_fitness: float | None = None
    stagnation_generations: int | None = None
    selection: SelectionCfg = field(default_factory=SelectionCfg)
    crossover: CrossoverCfg = field(default_factory=CrossoverCfg)
    mutation: MutationCfg = field(default_factory=MutationCfg)
    elitism: int = 2
    evaluation: EvaluationCfg = field(default_factory=EvaluationCfg)
    network: NetworkCfg = field(default_factory=NetworkCfg)
    restart: RestartCfg = field(default_factory=RestartCfg)
    islands: IslandsCfg = field(default_factory=IslandsCfg)

    @property
    def n_islands(self) -> int:
        """Effective number of islands (the island model only applies to the GA)."""
        return self.islands.count if self.algorithm == "ga" else 1

    def island_sizes(self) -> list[int]:
        """Individuals per island: even split, the first `P mod count` islands get one extra."""
        n = self.n_islands
        q, r = divmod(self.population_size, n)
        return [q + (1 if k < r else 0) for k in range(n)]

    @property
    def restart_gap(self) -> int:
        """Effective cool-down between two restarts."""
        return self.restart.patience if self.restart.min_gap is None else self.restart.min_gap

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        return _from_plain(cls, d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    # ---- overrides and diffs -----------------------------------------------
    def with_overrides(self, overrides: dict[str, Any]) -> "Config":
        d = self.to_dict()
        for key, value in overrides.items():
            parts = key.split(".")
            node = d
            for p in parts[:-1]:
                if p not in node or not isinstance(node[p], dict):
                    raise KeyError(f"unknown config key: {key}")
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"unknown config key: {key}")
            node[parts[-1]] = value
        return Config.from_dict(d)

    def diff(self, other: "Config") -> dict[str, tuple[Any, Any]]:
        """Return {dotted_key: (self_value, other_value)} for every differing leaf (name/version ignored)."""
        a, b = flatten(self.to_dict()), flatten(other.to_dict())
        out: dict[str, tuple[Any, Any]] = {}
        for k in a:
            if k in ("name", "version"):
                continue
            if a[k] != b.get(k):
                out[k] = (a[k], b.get(k))
        return out

    # ---- derived -----------------------------------------------------------
    @property
    def episodes_per_generation(self) -> int:
        return self.population_size * self.evaluation.episodes_per_eval

    @property
    def carries_elites(self) -> bool:
        """True when elites keep their old fitness and are not simulated again (generations after the first)."""
        return self.algorithm == "ga" and not self.evaluation.reevaluate_elites and self.elitism > 0

    def episodes_for_generation(self, gen: int) -> int:
        """Episodes simulated by generation `gen` (0-based)."""
        n = self.population_size - (self.elitism * self.n_islands if gen > 0 and self.carries_elites else 0)
        return n * self.evaluation.episodes_per_eval

    def generations_for_budget(self, budget: int) -> int:
        """Smallest number of generations whose simulated episodes reach `budget`."""
        total, g = 0, 0
        while total < budget and g < 5000:
            total += self.episodes_for_generation(g)
            g += 1
        return max(1, g)

    def validate(self) -> list[str]:
        e: list[str] = []
        if self.algorithm not in ALGORITHMS:
            e.append(f"Unknown algorithm '{self.algorithm}'.")
        if self.problem.name not in PROBLEMS:
            e.append(f"Unknown problem '{self.problem.name}'.")
        if not 0 <= self.seed <= 2_147_483_647:
            e.append("Seed must be between 0 and 2147483647.")
        if not 4 <= self.population_size <= 500:
            e.append("Population size must be between 4 and 500.")
        if not 1 <= self.max_generations <= 5000:
            e.append("Max generations must be between 1 and 5000.")
        if self.selection.method not in SELECTION_METHODS:
            e.append(f"Unknown selection method '{self.selection.method}'.")
        if not 2 <= self.selection.k <= 10:
            e.append("Tournament size k must be between 2 and 10.")
        if not 1.0 <= self.selection.s <= 2.0:
            e.append("Rank pressure s must be between 1 and 2.")
        if not 0.1 <= self.selection.tau <= 0.9:
            e.append("Truncation fraction tau must be between 0.1 and 0.9.")
        if self.crossover.method not in CROSSOVER_METHODS:
            e.append(f"Unknown crossover method '{self.crossover.method}'.")
        if not 0.0 <= self.crossover.rate <= 1.0:
            e.append("Crossover rate must be between 0 and 1.")
        if not 0.0 <= self.crossover.p_swap <= 1.0:
            e.append("p_swap must be between 0 and 1.")
        if not 0.0 <= self.crossover.alpha <= 1.0:
            e.append("BLX alpha must be between 0 and 1.")
        if not 1.0 <= self.crossover.eta <= 30.0:
            e.append("SBX eta must be between 1 and 30.")
        if self.mutation.method not in MUTATION_METHODS:
            e.append(f"Unknown mutation method '{self.mutation.method}'.")
        if not 0.0 <= self.mutation.rate <= 1.0:
            e.append("Mutation rate must be between 0 and 1.")
        if not 0.001 <= self.mutation.sigma <= 2.0:
            e.append("Sigma must be between 0.001 and 2.")
        if self.mutation.schedule not in SIGMA_SCHEDULES:
            e.append(f"Unknown sigma schedule '{self.mutation.schedule}'.")
        if not 0.0 < self.mutation.sigma_min <= max(self.mutation.sigma, 0.001):
            e.append("sigma_min must be positive and not larger than sigma.")
        if not 0.0 < self.mutation.gamma <= 1.0:
            e.append("gamma must be in (0, 1].")
        if not self.mutation.sigma_min <= self.mutation.sigma_max <= 5.0:
            e.append("sigma_max must be between sigma_min and 5.")
        if self.mutation.schedule in ADAPTIVE_SCHEDULES and self.mutation.sigma > self.mutation.sigma_max:
            e.append("sigma must not be larger than sigma_max for the adaptive schedules.")
        if not 0.0 <= self.mutation.tau <= 2.0:
            e.append("tau must be between 0 (auto) and 2.")
        if not 1 <= self.mutation.adapt_every <= 100:
            e.append("adapt_every must be between 1 and 100.")
        if not 0.5 <= self.mutation.c < 1.0:
            e.append("c must be in [0.5, 1).")
        if self.mutation.clip is not None and self.mutation.clip <= 0:
            e.append("Gene clip w_max must be positive.")
        if not 0 <= self.elitism <= self.population_size // 2:
            e.append(f"Elites must be between 0 and {self.population_size // 2} (half of the population).")
        if self.stagnation_generations is not None and not 5 <= self.stagnation_generations <= 1000:
            e.append("Stagnation generations must be between 5 and 1000.")
        ev = self.evaluation
        if ev.workers < 0:
            e.append("CPU workers must be 0 (auto) or more.")
        if not 1 <= ev.episodes_per_eval <= 10:
            e.append("Episodes per eval must be between 1 and 10.")
        if ev.seed_policy not in SEED_POLICIES:
            e.append(f"Unknown seed policy '{ev.seed_policy}'.")
        if not 1 <= ev.val_every <= 100:
            e.append("Validate-every must be between 1 and 100.")
        if not 1 <= ev.val_episodes <= 100:
            e.append("Validation episodes must be between 1 and 100.")
        if not 10 <= ev.final_episodes <= 500:
            e.append("Final episodes must be between 10 and 500.")
        if not 200 <= ev.max_steps <= 1000:
            e.append("Max episode steps must be between 200 and 1000.")
        if not 0.0 <= ev.min_on_pad_rate <= 1.0:
            e.append("Minimum on-pad rate must be between 0 and 1.")
        r = self.restart
        if not 5 <= r.patience <= 1000:
            e.append("Restart patience must be between 5 and 1000.")
        if not 1 <= r.keep <= max(1, self.population_size // 2):
            e.append(f"Restart keep must be between 1 and {max(1, self.population_size // 2)} (half of the population).")
        if r.min_gap is not None and not 1 <= r.min_gap <= 1000:
            e.append("Restart cool-down must be between 1 and 1000.")
        isl = self.islands
        if not 1 <= isl.count <= 8:
            e.append("Islands must be between 1 and 8.")
        else:
            small = self.population_size // isl.count
            if isl.count > 1:
                if small < 4:
                    e.append(f"Each island needs at least 4 individuals (population {self.population_size} / {isl.count} islands).")
                if self.elitism > small // 2:
                    e.append(f"Elites per island must not exceed half of the smallest island ({small // 2}).")
                if self.restart.enabled and self.restart.keep > max(1, small // 2):
                    e.append(f"Restart keep must not exceed half of the smallest island ({max(1, small // 2)}).")
                if not 1 <= isl.migrants <= max(1, small // 2):
                    e.append(f"Migrants must be between 1 and {max(1, small // 2)} (half of the smallest island).")
        if not 1 <= isl.migration_interval <= 100000:
            e.append("Migration interval must be between 1 and 100000 generations.")
        if isl.topology not in TOPOLOGIES:
            e.append(f"Unknown migration topology '{isl.topology}'.")
        if isl.migrant_policy not in MIGRANT_POLICIES:
            e.append(f"Unknown migrant policy '{isl.migrant_policy}'.")
        net = self.network
        if not 1 <= len(net.hidden) <= 3:
            e.append("Use 1 to 3 hidden layers.")
        if any(not 1 <= h <= 64 for h in net.hidden):
            e.append("Each hidden layer needs 1 to 64 neurons.")
        if net.activation not in ACTIVATIONS:
            e.append(f"Unknown activation '{net.activation}'.")
        if not 0.01 <= net.init_scale <= 3.0:
            e.append("Init scale must be between 0.01 and 3.")
        p = self.problem
        if not -12.0 < p.gravity < 0.0:
            e.append("Gravity must be between -12 and 0 (exclusive).")
        if not 0.0 <= p.wind_power <= 20.0:
            e.append("Wind power must be between 0 and 20.")
        if not 0.0 <= p.turbulence_power <= 2.0:
            e.append("Turbulence must be between 0 and 2.")
        if not 2 <= p.dim <= 200:
            e.append("Problem dimension must be between 2 and 200.")
        return e


# ---- tweakable keys (single source of truth for parameter control) ----------------
TWEAKABLE_PREFIXES = ("selection.", "crossover.", "mutation.", "restart.")
TWEAKABLE_KEYS = ("elitism", "max_generations", "target_fitness", "stagnation_generations")


def is_tweakable(key: str) -> bool:
    return key in TWEAKABLE_KEYS or key.startswith(TWEAKABLE_PREFIXES)


def tweakable_diff(old: Config, new: Config) -> dict[str, tuple[Any, Any]]:
    return {k: v for k, v in old.diff(new).items() if is_tweakable(k)}


def locked_diff(old: Config, new: Config) -> dict[str, tuple[Any, Any]]:
    return {k: v for k, v in old.diff(new).items() if not is_tweakable(k)}


def apply_tweaks(base: Config, changes: dict[str, tuple[Any, Any]]) -> Config:
    """Apply a {key: (old, new)} dict of tweakable changes, rejecting locked keys."""
    for k in changes:
        if not is_tweakable(k):
            raise ValueError(f"'{k}' cannot be changed after Start.")
    return base.with_overrides({k: v[1] for k, v in changes.items()})


def format_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# ---- helpers ------------------------------------------------------------------------
def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(x) for x in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _from_plain(cls: type, d: dict[str, Any]) -> Any:
    kwargs: dict[str, Any] = {}
    defaults = cls()
    for f in fields(cls):
        default = getattr(defaults, f.name)
        if f.name not in d:
            kwargs[f.name] = default
            continue
        v = d[f.name]
        if is_dataclass(default):
            kwargs[f.name] = _from_plain(type(default), v if isinstance(v, dict) else {})
        elif isinstance(default, tuple):
            kwargs[f.name] = tuple(int(x) for x in v)
        else:
            kwargs[f.name] = _coerce(default, v, f.name)
    return cls(**kwargs)


_OPTIONAL_TYPES = {"target_fitness": float, "stagnation_generations": int, "clip": float, "min_gap": int}


def _coerce(default: Any, v: Any, name: str = "") -> Any:
    if v is None:
        return None
    if default is None:
        return _OPTIONAL_TYPES.get(name, lambda x: x)(v)
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v


def replace(cfg: Config, **kw: Any) -> Config:
    return dataclasses.replace(cfg, **kw)
