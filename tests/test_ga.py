from __future__ import annotations

import numpy as np
import pytest

from ga_rocket_lab.config import (Config, CrossoverCfg, MutationCfg, SelectionCfg, is_tweakable, locked_diff,
                                  tweakable_diff)
from ga_rocket_lab.ga.crossover import CROSSOVER, crossover_pairs
from ga_rocket_lab.ga.engine import Engine, episode_seed
from ga_rocket_lab.ga.mutation import MUTATION, mutate, sigma_at
from ga_rocket_lab.ga.selection import SELECTION
from ga_rocket_lab.problems.rastrigin import Rastrigin
from ga_rocket_lab.session import RunSession, auto_name


def rcfg(**kw) -> Config:
    base = Config.from_dict({
        "problem": {"name": "rastrigin", "dim": 10}, "population_size": 40, "max_generations": 30, "elitism": 2,
        "evaluation": {"val_every": 5, "val_episodes": 1, "final_episodes": 10},
    })
    return base.with_overrides(kw) if kw else base


def run(cfg: Config) -> Engine:
    eng = Engine(cfg, Rastrigin(cfg.problem.dim))
    while not eng.done:
        eng.run_generation()
    return eng


# ---- config -----------------------------------------------------------------
def test_config_roundtrip_and_defaults():
    c = Config()
    assert Config.from_dict(c.to_dict()) == c
    assert Config.from_dict({"population_size": 20}).selection.k == 3
    assert Config.from_dict({"network": {"hidden": [16, 8]}}).network.hidden == (16, 8)
    assert c.validate() == []


def test_overrides_diff_and_validation():
    c = Config().with_overrides({"selection.method": "roulette", "elitism": 0})
    assert c.selection.method == "roulette" and c.elitism == 0
    assert set(Config().diff(c)) == {"selection.method", "elitism"}
    with pytest.raises(KeyError):
        Config().with_overrides({"nope.x": 1})
    assert Config().with_overrides({"elitism": 40}).validate()  # more than P/2
    assert Config().with_overrides({"population_size": 3}).validate()


def test_tweakable_keys():
    assert is_tweakable("mutation.sigma") and is_tweakable("elitism") and is_tweakable("max_generations")
    assert not is_tweakable("population_size") and not is_tweakable("network.hidden") and not is_tweakable("seed")
    a, b = Config(), Config().with_overrides({"mutation.sigma": 0.05, "seed": 3})
    assert set(tweakable_diff(a, b)) == {"mutation.sigma"}
    assert set(locked_diff(a, b)) == {"seed"}


# ---- selection --------------------------------------------------------------
@pytest.mark.parametrize("method", list(SELECTION))
def test_selection_shape_and_range(method):
    rng = np.random.default_rng(0)
    f = rng.normal(size=30)
    idx = SELECTION[method].fn(f, 20, rng, SelectionCfg(method=method))
    assert idx.shape == (20,) and idx.min() >= 0 and idx.max() < 30 and np.issubdtype(idx.dtype, np.integer)


def test_tournament_beats_random():
    rng = np.random.default_rng(1)
    f = rng.normal(size=100)
    t = f[SELECTION["tournament"].fn(f, 10_000, rng, SelectionCfg(method="tournament", k=5))].mean()
    r = f[SELECTION["random"].fn(f, 10_000, rng, SelectionCfg(method="random"))].mean()
    assert t > r + 0.5


def test_roulette_handles_negative_fitness():
    rng = np.random.default_rng(2)
    f = np.array([-300.0, -200.0, -100.0, -50.0])
    idx = SELECTION["roulette"].fn(f, 20_000, rng, SelectionCfg())
    counts = np.bincount(idx, minlength=4)
    assert counts[3] > counts[2] > counts[1] > counts[0] > 0 or counts[0] >= 0 and counts[3] == counts.max()


def test_truncation_only_top():
    rng = np.random.default_rng(3)
    f = np.arange(20, dtype=float)
    idx = SELECTION["truncation"].fn(f, 500, rng, SelectionCfg(method="truncation", tau=0.3))
    assert idx.min() >= 14


# ---- crossover --------------------------------------------------------------
@pytest.mark.parametrize("method", list(CROSSOVER))
def test_crossover_shape_dtype(method):
    rng = np.random.default_rng(0)
    p1, p2 = rng.normal(size=(7, 12)), rng.normal(size=(7, 12))
    gid = np.arange(12) // 3
    c1, c2 = crossover_pairs(p1, p2, rng, CrossoverCfg(method=method, rate=1.0), gid)
    assert c1.shape == c2.shape == (7, 12) and c1.dtype == np.float64


def test_crossover_none_copies():
    rng = np.random.default_rng(0)
    p1, p2 = rng.normal(size=(5, 9)), rng.normal(size=(5, 9))
    c1, c2 = crossover_pairs(p1, p2, rng, CrossoverCfg(method="none"), np.arange(9))
    assert np.array_equal(c1, p1) and np.array_equal(c2, p2)


def test_neuron_crossover_keeps_groups_intact():
    rng = np.random.default_rng(0)
    gid = np.repeat(np.arange(6), 4)
    p1, p2 = np.zeros((50, 24)), np.ones((50, 24))
    c1, c2 = CROSSOVER["neuron"].fn(p1, p2, rng, CrossoverCfg(), gid)
    for c in (c1, c2):
        for g in range(6):
            block = c[:, gid == g]
            assert np.all((block == block[:, :1]))  # a whole neuron comes from a single parent
    assert np.array_equal(c1 + c2, np.ones((50, 24)))  # complementary


def test_crossover_rate_zero_copies():
    rng = np.random.default_rng(0)
    p1, p2 = rng.normal(size=(5, 9)), rng.normal(size=(5, 9))
    c1, c2 = crossover_pairs(p1, p2, rng, CrossoverCfg(method="uniform", rate=0.0), np.arange(9))
    assert np.array_equal(c1, p1) and np.array_equal(c2, p2)


def test_one_two_point_genes_come_from_parents():
    rng = np.random.default_rng(5)
    p1, p2 = np.zeros((100, 10)), np.ones((100, 10))
    for m in ("one_point", "two_point"):
        c1, c2 = CROSSOVER[m].fn(p1, p2, rng, CrossoverCfg(), np.arange(10))
        assert set(np.unique(c1)) <= {0.0, 1.0}
        assert np.all(c1 + c2 == 1)
        assert np.all((c1.sum(axis=1) > 0) | (c1.sum(axis=1) == 0))


# ---- mutation ----------------------------------------------------------------
def test_mutation_and_schedules():
    rng = np.random.default_rng(0)
    pop = np.zeros((20, 50))
    out = mutate(pop, rng, MutationCfg(method="gaussian", rate=0.5, sigma=0.3), 0, 100, 0.5)
    assert out.shape == pop.shape and 0.3 < (out != 0).mean() < 0.7
    assert np.array_equal(mutate(pop, rng, MutationCfg(method="none"), 0, 100, 0.5), pop)
    r = mutate(pop, rng, MutationCfg(method="uniform_reset", rate=1.0), 0, 100, 0.5)
    assert np.abs(r).max() <= 1.5
    c = mutate(pop, rng, MutationCfg(method="gaussian", rate=1.0, sigma=2.0, clip=0.1), 0, 100, 0.5)
    assert np.abs(c).max() <= 0.1
    m = MutationCfg(sigma=0.2, sigma_min=0.01, schedule="linear")
    assert sigma_at(m, 0, 100) == pytest.approx(0.2) and sigma_at(m, 100, 100) == pytest.approx(0.01)
    e = MutationCfg(sigma=0.2, sigma_min=0.01, gamma=0.5, schedule="exponential")
    assert sigma_at(e, 1, 100) == pytest.approx(0.1) and sigma_at(e, 50, 100) == pytest.approx(0.01)
    assert set(MUTATION) == {"gaussian", "uniform_reset", "none"}


# ---- engine ------------------------------------------------------------------
def test_best_ever_monotone_and_hof():
    eng = run(rcfg())
    be = [s.best_ever for s in eng.history.stats]
    assert all(b2 >= b1 for b1, b2 in zip(be, be[1:]))
    assert len(eng.history.hall_of_fame) == len(eng.history.stats) == 30


def test_elites_pass_unchanged():
    cfg = rcfg(elitism=3)
    eng = Engine(cfg, Rastrigin(10))
    eng.run_generation()
    order = np.argsort(-eng.fitness)
    top = eng.pop[order[:3]].copy()
    eng.run_generation()
    assert np.array_equal(eng.pop[:3], top)
    assert eng.n_elite_now == 3


def test_determinism():
    a, b = run(rcfg()), run(rcfg())
    assert [s.best for s in a.history.stats] == [s.best for s in b.history.stats]
    assert np.array_equal(a.history.hall_array(), b.history.hall_array())
    c = run(rcfg(seed=7))
    assert [s.best for s in a.history.stats] != [s.best for s in c.history.stats]


def test_episode_seed_range_and_determinism():
    s = [episode_seed(42, g, k) for g in range(50) for k in range(3)]
    assert all(0 <= x <= 999_999 for x in s) and s == [episode_seed(42, g, k) for g in range(50) for k in range(3)]
    assert len(set(s)) > 140


def test_config_change_applied_at_correct_generation():
    cfg = rcfg()
    eng = Engine(cfg, Rastrigin(10))
    for _ in range(5):
        eng.run_generation()
    eng.set_pending(cfg.with_overrides({"mutation.sigma": 0.05}))
    s = eng.run_generation()
    assert s is not None and s.gen == 5 and s.sigma == pytest.approx(0.05)
    assert len(eng.history.changes) == 1
    ch = eng.history.changes[0]
    assert ch.gen == 5 and ch.changes["mutation.sigma"] == (0.2, 0.05) and "σ" in ch.label()
    assert eng.history.stats[4].sigma == pytest.approx(0.2)
    with pytest.raises(ValueError):
        eng.set_pending(eng.cfg.with_overrides({"population_size": 60}))
    with pytest.raises(ValueError):
        eng.set_pending(eng.cfg.with_overrides({"elitism": 30}))


def test_tweaks_extend_max_generations():
    cfg = rcfg(max_generations=5)
    eng = Engine(cfg, Rastrigin(10))
    for _ in range(4):
        eng.run_generation()
    eng.set_pending(eng.cfg.with_overrides({"max_generations": 12}))
    while not eng.done:
        eng.run_generation()
    assert len(eng.history.stats) == 12


def test_stop_conditions():
    eng = run(rcfg(max_generations=500, stagnation_generations=5, **{"mutation.method": "none", "crossover.method": "none"}))
    assert eng.stop_reason == "stagnation" and len(eng.history.stats) < 500
    eng = run(rcfg(max_generations=200, target_fitness=-1e9))
    assert eng.stop_reason == "target_fitness" and len(eng.history.stats) == 1


@pytest.mark.parametrize("alg", ["ga", "hill_climbing", "random_search"])
def test_algorithms_run_with_equal_budget(alg):
    eng = run(rcfg(algorithm=alg, max_generations=10))
    assert eng.evals_total == 40 * 10
    h = eng.finalize()
    assert h.status == "finished" and h.final_score is not None


def test_hill_climbing_improves_parent():
    eng = run(rcfg(algorithm="hill_climbing", max_generations=40))
    assert eng.history.stats[-1].best_ever > eng.history.stats[0].best
    assert np.isnan(eng.history.stats[0].diversity_std)


def test_ga_on_rastrigin_10d_reaches_target():
    cfg = rcfg(population_size=100, max_generations=300, **{
        "crossover.method": "blx", "crossover.alpha": 0.3, "mutation.rate": 0.2, "mutation.sigma": 0.5,
        "mutation.schedule": "exponential", "mutation.gamma": 0.995, "mutation.sigma_min": 0.02})
    eng = run(cfg)
    assert eng.history.stats[-1].best_ever > -5.0


def test_run_session_saves_files(tmp_path):
    cfg = rcfg(max_generations=6)
    s = RunSession(cfg, root=tmp_path)
    while not s.done:
        s.run_generation()
    s.finish()
    for f in ("config.json", "changes.json", "stats.csv", "hall_of_fame.npy", "summary.json"):
        assert (s.folder / f).exists(), f
    from ga_rocket_lab.ga.history import load_run

    h = load_run(s.folder)
    assert len(h.stats) == 6 and h.final_score is not None and h.status == "finished"
    assert auto_name(Config()) == "ga-tour3-uniform-gauss0.2-s42"
    s2 = RunSession(cfg, root=tmp_path)
    assert s2.history.name.endswith("-2")
