"""RunSession: one training run = engine + problem + on-disk recording. Used by the CLI, experiments and the UI worker."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable

from .champion import Champion
from .config import Config
from .ga.engine import Engine
from .ga.history import GenerationStats, RunHistory, RunRecorder
from .paths import runs_dir
from .problems.base import Problem
from .problems.factory import build_problem
from .sim.snapshot import Snapshot


def auto_name(cfg: Config) -> str:
    """`{alg}-{sel}-{cx}-{mut}-s{seed}`, e.g. `ga-tour3-uniform-gauss0.2-s42`."""
    m = cfg.mutation
    mut = {"gaussian": f"gauss{m.sigma:g}", "uniform_reset": f"reset{m.rate:g}", "none": "nomut"}[m.method]
    if cfg.algorithm == "random_search":
        return f"rs-s{cfg.seed}"
    if cfg.algorithm == "hill_climbing":
        return f"hc-{mut}-s{cfg.seed}"
    s = cfg.selection
    sel = {"roulette": "roul", "rank": f"rank{s.s:g}", "tournament": f"tour{s.k}", "truncation": f"trunc{s.tau:g}",
           "random": "rand"}[s.method]
    return f"ga-{sel}-{cfg.crossover.method}-{mut}-s{cfg.seed}"


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]+", "_", name).strip("_") or "run"


def unique_name(base: str, root: Path) -> str:
    existing = {p.name.split("_", 1)[1] for p in root.glob("*_*") if p.is_dir()} if root.exists() else set()
    name, i = base, 2
    while _slug(name) in existing:
        name = f"{base}-{i}"
        i += 1
    return name


class RunSession:
    def __init__(self, cfg: Config, save: bool = True, root: Path | None = None, problem: Problem | None = None):
        self.cfg = cfg
        self.problem = problem or build_problem(cfg)
        root = Path(root) if root is not None else runs_dir()
        name = cfg.name.strip() or auto_name(cfg)
        if save:
            name = unique_name(name, root)
        self.history = RunHistory(config=cfg, name=name)
        self.engine = Engine(cfg, self.problem, self.history)
        self.folder: Path | None = None
        self.recorder: RunRecorder | None = None
        if save:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.folder = root / f"{stamp}_{_slug(name)}"
            self.recorder = RunRecorder(self.folder, self.history)
        self._n_changes = 0

    def close(self) -> None:
        """Release the problem's resources (environments, worker processes)."""
        close = getattr(self.problem, "close", None)
        if close is not None:
            close()

    @property
    def done(self) -> bool:
        return self.engine.done

    def run_generation(self, on_step: Callable[[Snapshot], None] | None = None,
                       should_stop: Callable[[], bool] | None = None) -> GenerationStats | None:
        stats = self.engine.run_generation(on_step, should_stop)
        if stats is not None and self.recorder:
            self.recorder.add_stats(stats)
        if self.recorder and len(self.history.changes) != self._n_changes:
            self._n_changes = len(self.history.changes)
            self.recorder.save_changes()
        return stats

    def finish(self, progress: Callable[[int, int], None] | None = None,
               should_stop: Callable[[], bool] | None = None, error: bool = False) -> RunHistory:
        h = self.history
        try:
            if error:
                h.total_time_s = self.engine.active_time
            else:
                self.engine.finalize(progress, should_stop)
        finally:
            if error:
                h.status = "error"
            if self.recorder:
                self._write_best()
                self.recorder.finish()
        return h

    def best_champion(self, name: str | None = None) -> Champion | None:
        """The individual with the best validation score, in champion format (None for non-network problems)."""
        e, h = self.engine, self.history
        if e.best_val_genome is None or self.cfg.problem.name == "rastrigin":
            return None
        p = self.cfg.problem
        return Champion(
            name=name or h.name,
            hidden=self.cfg.network.hidden,
            activation=self.cfg.network.activation,
            genome=e.best_val_genome,
            trained_on={"gravity": p.gravity, "enable_wind": p.enable_wind, "wind_power": p.wind_power,
                        "turbulence_power": p.turbulence_power, "max_steps": self.cfg.evaluation.max_steps},
            source={"run": str(self.folder) if self.folder else None, "generation": h.best_val_generation,
                    "val_score": h.best_val_score, "final_score": h.final_score},
        )

    def _write_best(self) -> None:
        champ = self.best_champion()
        if champ is not None and self.folder is not None:
            champ.save(self.folder / "best.json")
