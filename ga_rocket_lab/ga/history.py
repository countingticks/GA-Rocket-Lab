"""Run history: per-generation statistics, config changes and (de)serialisation (SPEC 3.9, 10)."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config


@dataclass
class GenerationStats:
    gen: int
    best: float
    mean: float
    median: float
    worst: float
    std: float
    best_ever: float
    val_score: float  # NaN when not validated in this generation
    diversity_std: float
    diversity_dist: float
    evals_total: int
    env_steps_total: int
    landed: int
    crashed: int
    out_of_bounds: int
    timeout: int
    sigma: float
    wall_time_s: float
    val_on_pad: float = math.nan  # share of the validation terrains that ended landed on the pad (NaN: not validated / n.a.)
    champ_val_on_pad: float = math.nan  # validation on-pad rate of the run's champion so far (NaN: none / n.a.)
    sigma_lo: float = math.nan  # self_adaptive: smallest / largest sigma in the population (NaN for the other schedules)
    sigma_hi: float = math.nan
    on_pad: int = 0  # landed with both legs on the pad (subset of `landed`); absent in runs saved before it existed
    restart: int = 0  # 1 when this generation's population was partly re-initialised (restart on stagnation; any island)
    migration: int = 0  # 1 when migrants arrived on the islands just before this generation (island model)
    isl_best: str = ""  # island model: best / mean fitness of every island, ";"-separated (empty with a single population)
    isl_mean: str = ""


STATS_COLUMNS = [f.name for f in fields(GenerationStats)]


@dataclass
class ConfigChange:
    gen: int  # first generation affected
    changes: dict[str, tuple[Any, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"gen": self.gen, "changes": {k: [v[0], v[1]] for k, v in self.changes.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConfigChange":
        return cls(int(d["gen"]), {k: (v[0], v[1]) for k, v in d["changes"].items()})

    def label(self) -> str:
        from ..config import format_value

        parts = []
        for k, (old, new) in self.changes.items():
            short = {"mutation.sigma": "σ", "mutation.rate": "p_m", "crossover.rate": "cx rate", "elitism": "elites"}.get(
                k, k.split(".")[-1] if "." in k else k)
            parts.append(f"{short} {format_value(old)}→{format_value(new)}")
        return ", ".join(parts)


@dataclass
class RunHistory:
    config: Config
    name: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    changes: list[ConfigChange] = field(default_factory=list)
    stats: list[GenerationStats] = field(default_factory=list)
    hall_of_fame: list[np.ndarray] = field(default_factory=list)
    final_score: float | None = None
    solved: bool | None = None
    status: str = "running"  # running | finished | stopped | error
    best_val_score: float = float("nan")
    best_val_generation: int = -1
    best_val_on_pad: float | None = None  # validation on-pad rate of the champion (None: not recorded / n.a.)
    total_time_s: float = 0.0
    final_landed_rate: float | None = None  # on the final episodes (best-validated individual)
    final_on_pad_rate: float | None = None

    @property
    def tweaked(self) -> bool:
        return bool(self.changes)

    @property
    def restarts(self) -> list[int]:
        """Generation indices at which a restart happened (the first generation of the re-seeded population)."""
        return [s.gen for s in self.stats if s.restart]

    @property
    def migrations(self) -> list[int]:
        """Generation indices evaluated right after a migration event (island model)."""
        return [s.gen for s in self.stats if s.migration]

    @property
    def n_islands(self) -> int:
        return self.config.n_islands

    def island_array(self, name: str = "best") -> np.ndarray:
        """(generations, islands) array of the per-island best (or "mean") fitness; shape (G, 0) without islands."""
        attr = "isl_best" if name == "best" else "isl_mean"
        rows = [[float(x) for x in getattr(s, attr).split(";")] if getattr(s, attr) else [] for s in self.stats]
        n = max((len(r) for r in rows), default=0)
        out = np.full((len(rows), n), np.nan)
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
        return out

    def hall_array(self) -> np.ndarray:
        if not self.hall_of_fame:
            return np.zeros((0, 0))
        return np.vstack(self.hall_of_fame)

    def stats_array(self, name: str) -> np.ndarray:
        return np.array([getattr(s, name) for s in self.stats], dtype=np.float64)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "created_at": self.created_at,
            "status": self.status,
            "final_score": self.final_score,
            "solved": self.solved,
            "best_ever": self.stats[-1].best_ever if self.stats else None,
            "generations": len(self.stats),
            "evals_total": self.stats[-1].evals_total if self.stats else 0,
            "time_s": self.total_time_s,
            "best_val_score": None if math.isnan(self.best_val_score) else self.best_val_score,
            "best_val_generation": self.best_val_generation,
            "best_val_on_pad": self.best_val_on_pad,
            "tweaked": self.tweaked,
            "restarts": self.restarts,
            "islands": self.n_islands,
            "migrations": self.migrations,
            "final_landed_rate": self.final_landed_rate,
            "final_on_pad_rate": self.final_on_pad_rate,
        }


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(v)
    return v


def write_stats_csv(path: Path, stats: list[GenerationStats]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(STATS_COLUMNS)
        for s in stats:
            w.writerow([_fmt(getattr(s, c)) for c in STATS_COLUMNS])


def read_stats_csv(path: Path) -> list[GenerationStats]:
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            kw = {}
            for f in fields(GenerationStats):
                raw = row.get(f.name)
                if raw is None or raw == "":  # column missing in older runs
                    continue
                kw[f.name] = raw if f.type in ("str", str) else int(raw) if f.type in ("int", int) else float(raw)
            out.append(GenerationStats(**kw))
    return out


class RunRecorder:
    """Writes a run folder incrementally: config.json at start, stats.csv row per generation, summary at the end."""

    def __init__(self, folder: Path, history: RunHistory):
        self.folder = Path(folder)
        self.history = history
        self.folder.mkdir(parents=True, exist_ok=True)
        history.config.save(self.folder / "config.json")
        (self.folder / "changes.json").write_text("[]", encoding="utf-8")
        self._fh = open(self.folder / "stats.csv", "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._fh)
        self._w.writerow(STATS_COLUMNS)
        self._fh.flush()
        self.save_summary()

    def add_stats(self, s: GenerationStats) -> None:
        self._w.writerow([_fmt(getattr(s, c)) for c in STATS_COLUMNS])
        self._fh.flush()

    def save_changes(self) -> None:
        (self.folder / "changes.json").write_text(
            json.dumps([c.to_dict() for c in self.history.changes], indent=2), encoding="utf-8")

    def save_summary(self) -> None:
        (self.folder / "summary.json").write_text(json.dumps(self.history.summary(), indent=2), encoding="utf-8")

    def finish(self) -> None:
        self.save_changes()
        h = self.history
        if h.hall_of_fame:
            np.save(self.folder / "hall_of_fame.npy", h.hall_array())
        self.save_summary()
        self._fh.close()


def load_run(folder: str | Path) -> RunHistory:
    folder = Path(folder)
    cfg = Config.load(folder / "config.json")
    summ = json.loads((folder / "summary.json").read_text(encoding="utf-8")) if (folder / "summary.json").exists() else {}
    h = RunHistory(config=cfg, name=summ.get("name", folder.name), created_at=summ.get("created_at", ""))
    if (folder / "changes.json").exists():
        h.changes = [ConfigChange.from_dict(c) for c in json.loads((folder / "changes.json").read_text(encoding="utf-8"))]
    if (folder / "stats.csv").exists():
        h.stats = read_stats_csv(folder / "stats.csv")
    if (folder / "hall_of_fame.npy").exists():
        h.hall_of_fame = list(np.load(folder / "hall_of_fame.npy"))
    h.final_score = summ.get("final_score")
    h.solved = summ.get("solved")
    h.status = summ.get("status", "finished")
    bv = summ.get("best_val_score")
    h.best_val_score = float("nan") if bv is None else float(bv)
    h.best_val_generation = summ.get("best_val_generation", -1)
    h.best_val_on_pad = summ.get("best_val_on_pad")
    h.total_time_s = float(summ.get("time_s", 0.0))
    h.final_landed_rate = summ.get("final_landed_rate")
    h.final_on_pad_rate = summ.get("final_on_pad_rate")
    return h
