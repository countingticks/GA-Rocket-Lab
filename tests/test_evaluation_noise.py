"""Multi-terrain fitness (common random numbers) and elite re-evaluation / carry-over."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ga_rocket_lab.config import Config
from ga_rocket_lab.experiments.runner import Experiment, load_experiment
from ga_rocket_lab.ga.engine import Engine, episode_seed
from ga_rocket_lab.problems.base import EvalResult
from ga_rocket_lab.problems.lunar_lander import LunarLander
from ga_rocket_lab.problems.rastrigin import Rastrigin


class Noisy(Rastrigin):
    """Rastrigin whose 'episode' score depends on the terrain seed; records every evaluate() call."""

    def __init__(self, dim):
        super().__init__(dim)
        self.calls: list[tuple[int, list[int]]] = []

    def evaluate(self, genomes, episode_seeds, on_step=None, should_stop=None):
        self.calls.append((len(genomes), list(episode_seeds)))
        fit = np.mean([-self.f(genomes) + (s % 97) for s in episode_seeds], axis=0)
        n = len(genomes) * len(episode_seeds)
        return EvalResult(fit, n, n, np.full(len(genomes), -1, dtype=np.int64))


def cfg(**kw) -> Config:
    c = Config.from_dict({"problem": {"name": "rastrigin", "dim": 6}, "population_size": 20, "max_generations": 6,
                          "elitism": 3, "evaluation": {"val_every": 2, "val_episodes": 1, "final_episodes": 10}})
    return c.with_overrides(kw)


def run(c: Config):
    pr = Noisy(6)
    eng = Engine(c, pr)
    while not eng.done:
        eng.run_generation()
    return eng, pr


def test_config_roundtrip_and_old_configs():
    c = cfg(**{"evaluation.reevaluate_elites": False})
    assert Config.from_dict(c.to_dict()) == c
    d = Config().to_dict()
    del d["evaluation"]["reevaluate_elites"]
    old = Config.from_dict(d)
    assert old.evaluation.reevaluate_elites is True and old == Config()


def test_shared_seeds_within_generation_and_mean_fitness():
    eng, pr = run(cfg(**{"evaluation.episodes_per_eval": 3}))
    for g, (n, seeds) in enumerate(pr.calls):
        assert n == 20 and seeds == [episode_seed(42, g, k) for k in range(3)] and len(set(seeds)) == 3
    # fitness of the last generation = mean over its 3 terrains
    pop, seeds = eng.pop, pr.calls[-1][1]
    expect = np.mean([-Rastrigin.f(pop) + (s % 97) for s in seeds], axis=0)
    assert np.allclose(eng.fitness, expect)


def test_reeval_on_matches_legacy_and_counts_everything():
    eng, pr = run(cfg(**{"evaluation.episodes_per_eval": 2}))
    assert all(n == 20 for n, _ in pr.calls)
    assert eng.history.stats[-1].evals_total == 6 * 20 * 2


def test_carry_over_keeps_elite_fitness_and_skips_simulation():
    c = cfg(**{"evaluation.reevaluate_elites": False, "evaluation.episodes_per_eval": 2})
    pr = Noisy(6)
    eng = Engine(c, pr)
    eng.run_generation()
    order = np.argsort(-eng.fitness, kind="stable")[:3]
    old_fit, old_pop = eng.fitness[order].copy(), eng.pop[order].copy()
    eng.run_generation()
    assert pr.calls[1][0] == 17  # only the children were simulated
    assert np.array_equal(eng.pop[:3], old_pop) and np.array_equal(eng.fitness[:3], old_fit)
    assert len(eng.fitness) == 20
    while not eng.done:
        eng.run_generation()
    assert eng.history.stats[-1].evals_total == (20 + 5 * 17) * 2
    assert sum(1 for s in eng.history.stats if s.landed + s.crashed + s.out_of_bounds + s.timeout >= 0) == 6


def test_reeval_on_replaces_elite_fitness():
    c = cfg(**{"evaluation.episodes_per_eval": 1})  # default: re-evaluate
    pr = Noisy(6)
    eng = Engine(c, pr)
    eng.run_generation()
    order = np.argsort(-eng.fitness, kind="stable")[:3]
    old_fit = eng.fitness[order].copy()
    eng.run_generation()
    assert not np.allclose(eng.fitness[:3], old_fit)  # new terrain -> new score


def test_budget_generations_fair():
    c = cfg(**{"evaluation.reevaluate_elites": False})
    g = c.generations_for_budget(1000)
    assert sum(c.episodes_for_generation(i) for i in range(g)) >= 1000 > sum(c.episodes_for_generation(i) for i in range(g - 1))
    c2 = cfg()
    assert c2.generations_for_budget(1000) == 50


def test_rq7_preset_valid():
    exp = load_experiment(Path(__file__).resolve().parents[1] / "presets" / "rq7_evaluation_noise.json")
    assert exp.validate() == [] and exp.runs == 30 and exp.budget == 20000 and len(exp.variants) == 4
    gens = {v.name: exp.variant_config(v, 0).max_generations for v in exp.variants}
    assert gens["1 terrain"] == 400 and gens["3 terrains"] == 134
    assert gens["1 terrain, elites carried over"] > 400


def test_lunar_lander_fitness_is_mean_over_terrains():
    c = Config.from_dict({"population_size": 4, "evaluation": {"max_steps": 200}})
    pr = LunarLander(c)
    rng = np.random.default_rng(0)
    pop = pr.init_population(4, rng)
    seeds = [11, 22, 33]
    res = pr.evaluate(pop, seeds)
    singles = [pr.evaluate(pop, [s]).fitness for s in seeds]
    assert np.allclose(res.fitness, np.mean(singles, axis=0)) and res.episodes == 4 * 3
    pr.close()
