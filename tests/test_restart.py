"""Restart on stagnation: partial re-initialisation of the population after `patience` generations without progress."""
from __future__ import annotations

import numpy as np

from ga_rocket_lab.config import Config
from ga_rocket_lab.experiments.runner import load_experiment
from ga_rocket_lab.ga.engine import Engine
from ga_rocket_lab.ga.history import read_stats_csv, write_stats_csv
from ga_rocket_lab.problems.rastrigin import Rastrigin


def cfg(frozen: bool = True, **restart) -> Config:
    """frozen: no crossover / mutation, so nothing can ever improve after generation 0 (guaranteed stagnation)."""
    d = {"problem": {"name": "rastrigin", "dim": 6}, "population_size": 20, "max_generations": 40, "elitism": 2,
         "evaluation": {"val_every": 1, "val_episodes": 1, "final_episodes": 10},
         "restart": {"enabled": True, "patience": 5, "keep": 3, **restart}}
    if frozen:
        d["crossover"] = {"method": "none"}
        d["mutation"] = {"method": "none"}
    return Config.from_dict(d)


def run(c: Config, n: int | None = None) -> Engine:
    eng = Engine(c, Rastrigin(6))
    while not eng.done and (n is None or eng.gen < n):
        eng.run_generation()
    return eng


def test_defaults_off_and_identical():
    assert Config().restart.enabled is False
    a = run(cfg(frozen=False, enabled=False))
    b = run(Config.from_dict({k: v for k, v in cfg(frozen=False, enabled=False).to_dict().items() if k != "restart"}))
    assert [s.best for s in a.history.stats] == [s.best for s in b.history.stats]
    assert a.history.restarts == []


def test_no_restart_while_improving():
    c = cfg(frozen=False, patience=5)
    c = c.with_overrides({"mutation.sigma": 0.5, "mutation.rate": 0.3, "max_generations": 12})
    eng = run(c)
    val = eng.history.stats_array("val_score")
    # restarts only happen when no new best validation score for `patience` generations
    for r in eng.history.restarts:
        assert np.nanmax(val[r - 5:r]) <= np.nanmax(val[:r - 5]) + 1e-12


def test_restart_after_patience_and_cooldown():
    eng = run(cfg(patience=5))
    # gen 0 best is the only improvement -> due after gen 5, new population evaluated as gen 6, then every 6 generations
    assert eng.history.restarts[0] == 6
    gaps = np.diff(eng.history.restarts)
    assert (gaps >= 5).all()
    eng2 = run(cfg(patience=5, min_gap=12))
    assert (np.diff(eng2.history.restarts) >= 12).all() and len(eng2.history.restarts) < len(eng.history.restarts)


def test_keep_best_exactly_and_rest_is_new():
    c = cfg(patience=5, keep=4)
    eng = run(c, 6)  # generations 0..5 evaluated, restart due
    old_pop, old_fit = eng.pop.copy(), eng.fitness.copy()
    best4 = old_pop[np.argsort(-old_fit, kind="stable")[:4]]
    eng.run_generation()
    assert eng.history.restarts == [6]
    assert eng.n_elite_now == 4
    assert np.array_equal(eng.pop[:4], best4)
    assert not any(np.array_equal(r, o) for r in eng.pop[4:] for o in old_pop)


def test_champion_preserved_and_diversity_rises():
    eng = run(cfg(patience=5, keep=2))
    h = eng.history
    assert h.restarts
    champ = eng.best_val_genome.copy()
    assert h.best_val_generation == 0 or np.isfinite(h.best_val_score)
    assert eng.best_val == h.best_val_score
    assert np.array_equal(champ, eng.best_val_genome)
    div = h.stats_array("diversity_std")
    r = h.restarts[0]
    assert div[r] > div[r - 1] * 1.5  # frozen population collapses onto copies; fresh individuals bring diversity back
    assert all(h.stats[g].restart == 1 for g in h.restarts)


def test_keep_at_least_elites():
    eng = run(cfg(patience=5, keep=1, ), 7)
    assert eng.n_elite_now == 2


def test_adaptive_sigma_reset():
    c = cfg(frozen=False, patience=5).with_overrides({"mutation.schedule": "self_adaptive", "mutation.sigma": 0.3,
                                                      "mutation.sigma_min": 0.01})
    eng = Engine(c, Rastrigin(6))
    while not eng.done and not eng._rs_due:
        eng.run_generation()
    if eng._rs_due:
        eng.run_generation()
        assert (eng.sigmas[eng.n_elite_now:] == 0.3).all()
    c2 = c.with_overrides({"mutation.schedule": "one_fifth"})
    e2 = Engine(c2, Rastrigin(6))
    e2.run_generation()
    e2.sigma_global = 0.9
    e2._rs_due = True
    e2.run_generation()
    assert e2.sigma_global == 0.3


def test_config_roundtrip_and_old_config():
    c = cfg(min_gap=9)
    assert Config.from_dict(c.to_dict()) == c
    assert Config.from_dict({"population_size": 30}).restart == Config().restart
    assert c.restart_gap == 9 and cfg().restart_gap == 5
    assert Config().with_overrides({"restart.enabled": True, "restart.patience": 7}).validate() == []
    assert Config().with_overrides({"restart.patience": 1}).validate()


def test_stats_csv_roundtrip(tmp_path):
    eng = run(cfg(patience=5), 14)
    write_stats_csv(tmp_path / "s.csv", eng.history.stats)
    back = read_stats_csv(tmp_path / "s.csv")
    assert [s.gen for s in back if s.restart] == eng.history.restarts


def test_rq9_preset_loads():
    exp = load_experiment("presets/rq9_restart.json")
    assert [v.name for v in exp.variants] == ["No restart", "Restart patience 20", "Restart patience 40"]
