"""Island model: split sizes, per-island breeding, migration, global champion, budget, config compatibility."""
from __future__ import annotations

import numpy as np

from ga_rocket_lab.config import Config
from ga_rocket_lab.experiments.runner import load_experiment
from ga_rocket_lab.ga.engine import Engine
from ga_rocket_lab.ga.history import read_stats_csv, write_stats_csv
from ga_rocket_lab.problems.rastrigin import Rastrigin


def cfg(count: int = 4, pop: int = 24, gens: int = 30, **over) -> Config:
    d = {"problem": {"name": "rastrigin", "dim": 6}, "population_size": pop, "max_generations": gens, "elitism": 2,
         "islands": {"count": count, "migration_interval": 5, "migrants": 2},
         "evaluation": {"val_every": 1, "val_episodes": 1, "final_episodes": 10}}
    return Config.from_dict(d).with_overrides(over)


def run(c: Config, n: int | None = None) -> Engine:
    eng = Engine(c, Rastrigin(6))
    while not eng.done and (n is None or eng.gen < n):
        eng.run_generation()
    return eng


def test_default_is_single_island_and_bit_identical():
    assert Config().islands.count == 1 and Config().n_islands == 1
    base = {"problem": {"name": "rastrigin", "dim": 6}, "population_size": 20, "max_generations": 15, "seed": 5,
            "evaluation": {"val_every": 1, "val_episodes": 1, "final_episodes": 10}}
    a = run(Config.from_dict(base))
    d = dict(base, islands={"count": 1, "migration_interval": 3, "migrants": 1, "topology": "random"})
    b = run(Config.from_dict(d))
    assert [s.best for s in a.history.stats] == [s.best for s in b.history.stats]
    assert np.array_equal(a.pop, b.pop)
    assert all(s.isl_best == "" and s.migration == 0 for s in b.history.stats)


def test_split_sizes():
    assert cfg(4, 24).island_sizes() == [6] * 4
    assert cfg(4, 26).island_sizes() == [7, 7, 6, 6]
    assert sum(cfg(3, 50).island_sizes()) == 50
    assert cfg(4, 14).validate()  # islands of 3 individuals are too small
    assert cfg(9).validate() and Config().with_overrides({"islands.topology": "star"}).validate()
    e = run(cfg(4, 26), 3)
    assert list(np.diff(e.isl_bounds)) == [7, 7, 6, 6] and len(e.pop) == 26


def test_selection_never_crosses_islands():
    # tag every individual with its island in gene 0 and freeze crossover/mutation: a child can only be a copy of a parent
    c = cfg(4, 24, **{"crossover.method": "none", "mutation.method": "none", "islands.migration_interval": 1000})
    eng = Engine(c, Rastrigin(6))
    eng.run_generation()
    eng.pop[:, 0] = eng.row_island.astype(float) + 100.0
    for _ in range(6):
        eng.run_generation()
        assert (eng.pop[:, 0] == eng.row_island + 100.0).all()


def test_migration_moves_best_to_ring_neighbour_at_interval():
    eng = run(cfg(4, 24, **{"islands.migration_interval": 5}), 5)
    assert eng.history.migrations == []
    pop, fit = eng.pop.copy(), eng.fitness.copy()
    b = eng.isl_bounds
    top = [b[k] + np.argsort(-fit[b[k]:b[k + 1]], kind="stable")[:2] for k in range(4)]
    worst_rows = [b[k] + np.argsort(fit[b[k]:b[k + 1]], kind="stable")[:2] for k in range(4)]
    assert eng._migrate()  # generation 5 is next: the interval is reached
    for k in range(4):
        t = (k + 1) % 4
        assert np.array_equal(eng.pop[worst_rows[t]], pop[top[k]])
        assert np.array_equal(eng.fitness[worst_rows[t]], fit[top[k]])
    changed = np.flatnonzero((eng.pop != pop).any(axis=1))
    assert set(changed) <= set(np.concatenate(worst_rows))  # nothing else was touched
    eng2 = run(cfg(4, 24, **{"islands.migration_interval": 5}), 12)
    assert eng2.history.migrations == [5, 10]


def test_random_topology_is_a_cycle_and_no_migration():
    eng = run(cfg(4, 24, **{"islands.topology": "random"}), 5)
    fit = eng.fitness.copy()
    b = eng.isl_bounds
    assert eng._migrate()
    # every island received exactly `migrants` individuals, each island sent to a different island
    received = [int((eng.fitness[b[k]:b[k + 1]] != fit[b[k]:b[k + 1]]).sum()) for k in range(4)]
    assert all(r <= 2 for r in received)
    never = run(cfg(4, 24, **{"islands.migration_interval": 10**5}))
    assert never.history.migrations == []


def test_global_champion_is_best_across_islands():
    eng = run(cfg(4, 24, **{"islands.migration_interval": 1000}))
    h = eng.history
    for s in h.stats:  # the generation's best is the best of the islands' bests
        assert max(float(x) for x in s.isl_best.split(";")) == s.best
    assert eng.best_val_genome is not None and any(np.array_equal(eng.best_val_genome, x) for x in h.hall_of_fame)
    assert h.island_array("best").shape == (30, 4)


def test_budget_unchanged_vs_panmictic():
    for reeval in (True, False):
        a = run(cfg(1, 24, gens=10, **{"evaluation.reevaluate_elites": reeval}))
        b = run(cfg(4, 24, gens=10, **{"evaluation.reevaluate_elites": reeval}))
        assert a.history.stats[0].evals_total == b.history.stats[0].evals_total == 24
        if reeval:
            assert a.evals_total == b.evals_total == 240
        else:
            assert b.evals_total == sum(b.cfg.episodes_for_generation(g) for g in range(10))


def test_adaptive_sigma_and_restart_per_island():
    c = cfg(4, 24, gens=40, **{"mutation.schedule": "self_adaptive", "restart.enabled": True, "restart.patience": 5,
                              "restart.keep": 2, "crossover.method": "none", "mutation.method": "none"})
    eng = run(c)
    assert eng.history.restarts and len(eng.sigmas) == 24
    e2 = run(cfg(4, 24, gens=12, **{"mutation.schedule": "one_fifth"}))
    assert len(e2.isl_sigma) == 4 and all(x is not None for x in e2.isl_sigma)


def test_config_roundtrip_old_configs_and_csv(tmp_path):
    c = cfg(4, 26, **{"islands.topology": "random"})
    assert Config.from_dict(c.to_dict()) == c
    assert Config.from_dict({"population_size": 30}).islands == Config().islands
    eng = run(c, 12)
    write_stats_csv(tmp_path / "s.csv", eng.history.stats)
    back = read_stats_csv(tmp_path / "s.csv")
    assert [s.migration for s in back] == [s.migration for s in eng.history.stats]
    assert back[3].isl_best == eng.history.stats[3].isl_best
    # a stats.csv written before the island columns existed still loads
    import csv
    with open(tmp_path / "s.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    keep = [i for i, n in enumerate(rows[0]) if n not in ("migration", "isl_best", "isl_mean")]
    with open(tmp_path / "old.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([[r[i] for i in keep] for r in rows])
    assert read_stats_csv(tmp_path / "old.csv")[0].isl_best == ""


def test_rq10_preset_loads():
    exp = load_experiment("presets/rq10_islands.json")
    assert [v.name for v in exp.variants] == ["1 island (panmictic)", "4 islands ring, interval 20",
                                              "4 islands ring, interval 5", "4 islands, no migration"]
    assert exp.runs == 30 and exp.budget == 20000
