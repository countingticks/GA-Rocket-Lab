"""Parallel population evaluation: bit-identical to the serial path, persistent pool, experiments stay serial."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ga_rocket_lab.config import Config
from ga_rocket_lab.experiments.runner import load_experiment
from ga_rocket_lab.ga.engine import Engine
from ga_rocket_lab.problems.lunar_lander import LunarLander
from ga_rocket_lab.sim.parallel import resolve_workers


def cfg(workers: int, **over) -> Config:
    d = {"population_size": 12, "max_generations": 3, "elitism": 2, "seed": 7,
         "evaluation": {"episodes_per_eval": 2, "max_steps": 200, "val_every": 1, "val_episodes": 2,
                        "final_episodes": 10, "workers": workers}}
    return Config.from_dict(d).with_overrides(over)


def test_workers_config():
    assert Config().evaluation.workers == 0
    assert resolve_workers(0) >= 1 and resolve_workers(1) == 1 and resolve_workers(3) == 3
    assert Config().with_overrides({"evaluation.workers": -1}).validate()


def test_serial_path_has_no_pool():
    prob = LunarLander(cfg(1))
    pop = prob.init_population(6, np.random.default_rng(0))
    res = prob.evaluate(pop, [11, 12])
    assert prob._pool is None and res.fitness.shape == (6,)
    prob.close()


@pytest.mark.parametrize("islands", [1, 2])
def test_parallel_matches_serial(islands):
    over = {"islands.count": islands, "islands.migration_interval": 1, "islands.migrants": 1}
    engines = []
    for w in (1, 2):
        prob = LunarLander(cfg(w, **over))
        eng = Engine(prob.cfg, prob)
        try:
            while not eng.done:
                eng.run_generation()
            eng.finalize()
        finally:
            prob.close()
        engines.append(eng)
    a, b = engines
    assert [s.best for s in a.history.stats] == [s.best for s in b.history.stats]
    assert [s.mean for s in a.history.stats] == [s.mean for s in b.history.stats]
    assert [(s.landed, s.crashed, s.timeout, s.on_pad, s.env_steps_total) for s in a.history.stats] == \
           [(s.landed, s.crashed, s.timeout, s.on_pad, s.env_steps_total) for s in b.history.stats]
    assert np.array_equal(a.fitness, b.fitness) and np.array_equal(a.outcomes, b.outcomes)
    assert np.array_equal(a.on_pad, b.on_pad) and np.array_equal(a.pop, b.pop)
    assert a.history.final_score == b.history.final_score


def test_evaluate_arrays_identical_and_pool_reused():
    ser, par = LunarLander(cfg(1)), LunarLander(cfg(2))
    try:
        rng = np.random.default_rng(3)
        pids = set()
        for g in range(3):
            pop = ser.init_population(14, rng)
            seeds = [100 + g, 200 + g]
            a, b = ser.evaluate(pop, seeds), par.evaluate(pop, seeds)
            assert np.array_equal(a.fitness, b.fitness) and np.array_equal(a.outcomes, b.outcomes)
            assert np.array_equal(a.on_pad, b.on_pad) and a.env_steps == b.env_steps and a.episodes == b.episodes
            pids |= par._pool.pids
        assert par._pool.starts == 1 and 1 <= len(pids) <= 2
        # many seeds for one genome (validation / final score)
        seeds = list(range(40))
        ra, rb = ser.genome_episodes_full(pop[0], seeds), par.genome_episodes_full(pop[0], seeds)
        assert all(np.array_equal(x, y) for x, y in zip(ra, rb)) and par._pool.starts == 1
    finally:
        ser.close(); par.close()
    assert par._pool is None


def test_sink_decides_parallel():
    prob = LunarLander(cfg(2))
    calls = []

    class Sink:
        def __init__(self, ok): self.ok = ok
        def parallel_ok(self): return self.ok
        def __call__(self, snap): calls.append(snap)

    pop = prob.init_population(4, np.random.default_rng(1))
    try:
        prob.evaluate(pop, [1], Sink(False))
        assert prob._pool is None and calls  # visual mode: serial lockstep with snapshots
        n = len(calls)
        prob.evaluate(pop, [1], Sink(True))
        assert prob._pool is not None and len(calls) == n  # Turbo: pool, no snapshots
    finally:
        prob.close()


def test_stop_aborts():
    prob = LunarLander(cfg(2))
    try:
        res = prob.evaluate(prob.init_population(8, np.random.default_rng(1)), [1], None, lambda: True)
        assert res.aborted
    finally:
        prob.close()


def test_experiment_runs_force_one_worker():
    exp = load_experiment(Path(__file__).resolve().parents[1] / "presets" / "rq1_baselines.json")
    exp.base_overrides = dict(exp.base_overrides or {}, **{"evaluation.workers": 0})
    assert exp.variant_config(exp.variants[0], 0).evaluation.workers == 1
