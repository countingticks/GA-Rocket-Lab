"""Experiment runner: variants x runs, equal episode budget, one run per process (SPEC 9, 11)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import Config
from ..criteria import is_solved
from ..paths import PROJECT_ROOT, experiments_dir

RUN_SEED_BASE = 1000


@dataclass
class Variant:
    name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    group: str = ""  # variants are only compared with variants of the same group


@dataclass
class Experiment:
    name: str
    base_config: str | dict = "presets/default.json"  # path (relative to the project) or an inline config dict
    runs: int = 30
    budget_mode: str = "episodes"  # episodes | generations
    budget: int = 10_000
    variants: list[Variant] = field(default_factory=list)
    base_overrides: dict[str, Any] = field(default_factory=dict)
    question: str = ""  # plain-language research question shown in the UI (falls back to the name)

    def to_dict(self) -> dict[str, Any]:
        d = {"name": self.name, "base_config": self.base_config, "runs": self.runs, "budget_mode": self.budget_mode,
             "budget": self.budget, "variants": [{"name": v.name, "overrides": v.overrides, **({"group": v.group} if v.group else {})}
                                                                for v in self.variants]}
        if self.base_overrides:
            d["base_overrides"] = self.base_overrides
        if self.question:
            d["question"] = self.question
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Experiment":
        return cls(d["name"], d.get("base_config", "presets/default.json"), int(d.get("runs", 30)),
                   d.get("budget_mode", "episodes"), int(d.get("budget", 10_000)),
                   [Variant(v["name"], dict(v.get("overrides", {})), v.get("group", "")) for v in d["variants"]],
                   dict(d.get("base_overrides", {})), str(d.get("question", "")))

    def base(self) -> Config:
        if isinstance(self.base_config, dict):
            cfg = Config.from_dict(self.base_config)
        else:
            p = Path(self.base_config)
            cfg = Config.load(p if p.is_absolute() else PROJECT_ROOT / p)
        return cfg.with_overrides(self.base_overrides) if self.base_overrides else cfg

    def variant_config(self, variant: Variant, run_index: int) -> Config:
        cfg = self.base().with_overrides(variant.overrides)
        cfg = cfg.with_overrides({"evaluation.workers": 1})  # runs are already spread over the cores
        cfg = cfg.with_overrides({"seed": RUN_SEED_BASE + run_index, "target_fitness": None,
                                  "stagnation_generations": None, "name": ""})
        gens = self.budget if self.budget_mode == "generations" else cfg.generations_for_budget(self.budget)
        return cfg.with_overrides({"max_generations": max(1, min(5000, gens))})

    def validate(self) -> list[str]:
        errs = []
        if not self.variants:
            errs.append("The experiment needs at least one variant.")
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            errs.append("Variant names must be unique.")
        if self.runs < 1:
            errs.append("Runs per variant must be at least 1.")
        for v in self.variants:
            try:
                cfg = self.variant_config(v, 0)
            except KeyError as e:
                errs.append(f"Variant '{v.name}': {e}")
                continue
            errs += [f"Variant '{v.name}': {m}" for m in cfg.validate()]
        return errs

    def total_runs(self) -> int:
        return self.runs * len(self.variants)


def load_experiment(path: str | Path) -> Experiment:
    return Experiment.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]+", "_", name).strip("_") or "variant"


def run_dir(out: Path, variant: Variant, run_index: int) -> Path:
    return out / "runs" / slug(variant.name) / str(RUN_SEED_BASE + run_index)


# ---------------------------------------------------------------------------- one run (worker process)
def execute_run(task: tuple[dict, str, str]) -> dict:
    """task = (config dict, output folder, variant name). Runs one training run headlessly and stores its files."""
    from ..ga.history import write_stats_csv
    from ..session import RunSession

    cfg_dict, folder, variant = task
    cfg = Config.from_dict(cfg_dict).with_overrides({"evaluation.workers": 1})  # one run per core already
    out = Path(folder)
    done = out / "result.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sess = RunSession(cfg, save=False)
    try:
        while not sess.done:
            sess.run_generation()
        h = sess.finish()
    finally:
        sess.problem.close() if hasattr(sess.problem, "close") else None
    thr = sess.problem.solved_threshold
    ets = None
    if thr is not None:
        for s in h.stats:
            if s.val_score == s.val_score and is_solved(cfg, s.val_score, s.val_on_pad, thr):
                ets = s.evals_total
                break
    res = {"variant": variant, "seed": cfg.seed, "final_score": h.final_score, "solved": h.solved,
           "best_ever": h.stats[-1].best_ever, "best_val": None if h.best_val_score != h.best_val_score else h.best_val_score,
           "episodes": h.stats[-1].evals_total, "generations": len(h.stats), "episodes_to_solve": ets,
           "time_s": time.time() - t0,
           "landed_rate": h.final_landed_rate, "on_pad_rate": h.final_on_pad_rate}
    write_stats_csv(out / "stats.csv", h.stats)
    done.write_text(json.dumps(res), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------- orchestration
@dataclass
class ExperimentProgress:
    done: int
    total: int
    per_variant: dict[str, int]
    message: str = ""


class ExperimentRunner:
    """Runs an experiment with a process pool; `cancel()` terminates the workers (partial results stay on disk)."""

    def __init__(self, exp: Experiment, workers: int | None = None, out_root: Path | None = None,
                 out_dir: Path | None = None, progress: Callable[[ExperimentProgress], None] | None = None,
                 log: Callable[[str], None] | None = None):
        self.exp = exp
        self.workers = max(1, workers or max(1, (os.cpu_count() or 2) - 1))
        if out_dir is None:
            root = Path(out_root) if out_root is not None else experiments_dir()
            out_dir = root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{slug(exp.name)}"
        self.out_dir = Path(out_dir)
        self.progress = progress or (lambda p: None)
        self.log = log or (lambda m: None)
        self._cancel = False
        self._pool: ProcessPoolExecutor | None = None
        self.cancelled = False

    def cancel(self) -> None:
        self._cancel = True
        pool = self._pool
        if pool is not None:
            for proc in list(getattr(pool, "_processes", {}).values()):
                try:
                    proc.terminate()
                except Exception:
                    pass

    def run(self) -> Path:
        exp = self.exp
        errs = exp.validate()
        if errs:
            raise ValueError("; ".join(errs))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "experiment.json").write_text(json.dumps(
            {**exp.to_dict(), "resolved": {v.name: exp.variant_config(v, 0).to_dict() for v in exp.variants}}, indent=2),
            encoding="utf-8")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        tasks = []
        for r in range(exp.runs):  # interleave variants so partial results stay balanced
            for v in exp.variants:
                tasks.append((v, r))
        per_variant = {v.name: 0 for v in exp.variants}
        done = 0
        total = len(tasks)
        pending_iter = iter(tasks)
        running: dict = {}
        self.log(f"{total} runs, {self.workers} workers, output {self.out_dir}")
        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            self._pool = pool

            def submit_next() -> bool:
                try:
                    v, r = next(pending_iter)
                except StopIteration:
                    return False
                cfg = exp.variant_config(v, r)
                fut = pool.submit(execute_run, (cfg.to_dict(), str(run_dir(self.out_dir, v, r)), v.name))
                running[fut] = (v, r)
                return True

            for _ in range(self.workers * 2):
                if not submit_next():
                    break
            while running and not self._cancel:
                finished, _ = wait(list(running), timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in finished:
                    v, r = running.pop(fut)
                    try:
                        res = fut.result()
                        self.log(f"done {v.name} run {r}: final {res['final_score']:.1f}" if res["final_score"] is not None
                                 else f"done {v.name} run {r}")
                    except Exception as exc:  # a failing run must not kill the experiment
                        self.log(f"ERROR {v.name} run {r}: {exc}")
                    done += 1
                    per_variant[v.name] += 1
                    self.progress(ExperimentProgress(done, total, dict(per_variant)))
                    if not self._cancel:
                        submit_next()
            if self._cancel:
                self.cancelled = True
                self.log("cancelled")
                for fut in running:
                    fut.cancel()
            self._pool = None
        return self.out_dir


# ---------------------------------------------------------------------------- loading results
def load_results(out_dir: Path) -> dict[str, list[dict]]:
    """variant name -> list of result.json dicts found on disk (sorted by seed)."""
    exp = json.loads((out_dir / "experiment.json").read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for v in exp["variants"]:
        folder = out_dir / "runs" / slug(v["name"])
        rs = []
        if folder.exists():
            for sub in sorted(folder.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 0):
                f = sub / "result.json"
                if f.exists():
                    try:
                        rs.append(json.loads(f.read_text(encoding="utf-8")))
                    except Exception:
                        pass
        out[v["name"]] = rs
    return out


def run_experiment_cli(args) -> int:
    from .report import analyze

    if args.analyze_only:
        out_dir = Path(args.experiment)
    else:
        exp = load_experiment(args.experiment)
        if args.runs:
            exp.runs = args.runs
        if args.budget:
            exp.budget = args.budget
        errs = exp.validate()
        if errs:
            print("Invalid experiment:\n  " + "\n  ".join(errs))
            return 2
        t0 = time.time()
        last = {"t": 0.0}

        def prog(p: ExperimentProgress) -> None:
            if time.time() - last["t"] > 5 or p.done == p.total:
                last["t"] = time.time()
                el = time.time() - t0
                eta = el / p.done * (p.total - p.done) if p.done else 0
                print(f"[{p.done}/{p.total}] elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)

        runner = ExperimentRunner(exp, args.workers, Path(args.out) if args.out else None, progress=prog,
                                  log=lambda m: print(m, flush=True) if m.startswith(("ERROR", "cancel", "%d" % exp.total_runs())) else None)
        try:
            out_dir = runner.run()
        except KeyboardInterrupt:
            runner.cancel()
            return 130
    paths = analyze(out_dir)
    print("results written:", ", ".join(p.name for p in paths))
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0
