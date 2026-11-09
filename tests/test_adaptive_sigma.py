"""Adaptive mutation step size: self-adaptive sigma (per individual) and Rechenberg's 1/5 success rule."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ga_rocket_lab.config import Config, MutationCfg
from ga_rocket_lab.experiments.runner import load_experiment
from ga_rocket_lab.ga.engine import Engine
from ga_rocket_lab.ga.history import read_stats_csv, write_stats_csv
from ga_rocket_lab.ga.mutation import one_fifth_update, resolve_tau, self_adapt_sigma
from ga_rocket_lab.problems.rastrigin import Rastrigin


def cfg(schedule: str, **mut) -> Config:
    m = {"schedule": schedule, "sigma": 0.5, "sigma_min": 0.02, "rate": 0.2, **mut}
    return Config.from_dict({"problem": {"name": "rastrigin", "dim": 6}, "population_size": 20, "max_generations": 12,
                             "elitism": 3, "mutation": m, "evaluation": {"val_every": 3, "val_episodes": 1, "final_episodes": 10}})


def run(c: Config) -> Engine:
    eng = Engine(c, Rastrigin(6))
    while not eng.done:
        eng.run_generation()
    return eng


def test_tau_default_and_override():
    assert resolve_tau(MutationCfg(), 212) == pytest.approx(1 / math.sqrt(212))
    assert resolve_tau(MutationCfg(tau=0.3), 212) == 0.3


def test_sigma_formula_and_clamp():
    rng = np.random.default_rng(1)
    m = MutationCfg(sigma_min=0.02, sigma_max=1.0)
    parent = np.full(1000, 0.5)
    out = self_adapt_sigma(parent, rng, m, 212)
    z = np.log(out / 0.5) / resolve_tau(m, 212)
    assert abs(z.mean()) < 0.1 and abs(z.std() - 1) < 0.1  # sigma' = sigma * exp(tau * N(0,1))
    assert np.all(self_adapt_sigma(np.full(100, 5.0), rng, m, 212) == 1.0)
    assert np.all(self_adapt_sigma(np.full(100, 1e-6), rng, m, 212) == 0.02)


def test_one_fifth_rule():
    m = MutationCfg(c=0.85, sigma_min=0.02, sigma_max=1.0)
    assert one_fifth_update(0.4, 0.5, m) == pytest.approx(0.4 / 0.85)
    assert one_fifth_update(0.4, 0.1, m) == pytest.approx(0.4 * 0.85)
    assert one_fifth_update(0.4, 0.2, m) == pytest.approx(0.4 * 0.85)  # exactly 1/5 is not "more than"
    assert one_fifth_update(0.99, 0.9, m) == 1.0 and one_fifth_update(0.021, 0.0, m) == 0.02


def test_self_adaptive_engine_elites_keep_sigma_and_history():
    c = cfg("self_adaptive")
    eng = Engine(c, Rastrigin(6))
    eng.run_generation()
    assert np.all(eng.sigmas == 0.5) and eng.pop.shape == (20, 6)  # initial sigma_i = mutation.sigma
    for _ in range(4):
        before_pop, before_sig, fit = eng.pop.copy(), eng.sigmas.copy(), eng.fitness.copy()
        eng.run_generation()
        top = np.argsort(-fit, kind="stable")[:3]
        assert np.array_equal(eng.pop[:3], before_pop[top]) and np.array_equal(eng.sigmas[:3], before_sig[top])
    assert eng.sigmas.min() >= 0.02 and eng.sigmas.max() <= 1.0 and eng.sigmas.std() > 0
    s = eng.history.stats[-1]
    assert s.sigma == pytest.approx(eng.sigmas.mean()) and s.sigma_lo == eng.sigmas.min() and s.sigma_hi == eng.sigmas.max()


def test_self_adaptive_crossover_averages_sigma():
    c = cfg("self_adaptive", tau=0.0001, sigma_min=0.001)
    eng = Engine(c, Rastrigin(6))
    eng.run_generation()
    eng.sigmas = np.linspace(0.1, 0.9, 20)
    eng.run_generation()
    ch = eng.sigmas[3:]
    assert ch.min() > 0.1 and ch.max() < 0.9  # children sigmas are means of two parents (tiny tau)


def test_one_fifth_engine_adapts_every_k_generations():
    c = cfg("one_fifth", adapt_every=3)
    eng = Engine(c, Rastrigin(6))
    sig = []
    for _ in range(9):
        eng.run_generation()
        sig.append(eng.history.stats[-1].sigma)
    assert sig[:4] == [0.5] * 4  # constant until the first update (after generation 3's offspring)
    assert len(set(sig)) > 1 and all(0.02 <= x <= 1.0 for x in sig)
    assert math.isnan(eng.history.stats[-1].sigma_lo)


def test_one_fifth_increases_when_success_high_and_decreases_otherwise():
    c = cfg("one_fifth", adapt_every=1)
    eng = Engine(c, Rastrigin(6))
    eng.run_generation()
    eng.run_generation()
    s0 = eng.sigma_global
    eng._parent_fit = np.full(17, -1e9)  # every child beats its parent
    eng._adapt_one_fifth(np.zeros(20))
    assert eng.sigma_global == pytest.approx(min(1.0, s0 / 0.85))
    s1 = eng.sigma_global
    eng._parent_fit = np.full(17, 1e9)  # none does
    eng._adapt_one_fifth(np.zeros(20))
    assert eng.sigma_global == pytest.approx(s1 * 0.85)


@pytest.mark.parametrize("schedule", ["constant", "self_adaptive", "one_fifth"])
def test_schedules_run_and_are_deterministic(schedule):
    a, b = run(cfg(schedule)), run(cfg(schedule))
    assert np.array_equal(a.history.stats_array("sigma"), b.history.stats_array("sigma"))
    assert np.array_equal(a.history.hall_array(), b.history.hall_array())


def test_config_roundtrip_and_old_configs_load():
    c = cfg("self_adaptive", tau=0.05, adapt_every=7, c=0.9, sigma_max=0.8)
    assert Config.from_dict(c.to_dict()) == c and Config.from_dict(c.to_dict()).validate() == []
    old = Config().to_dict()
    for k in ("sigma_max", "tau", "adapt_every", "c"):
        old["mutation"].pop(k)
    loaded = Config.from_dict(old)
    assert loaded == Config() and loaded.mutation.schedule == "constant"
    assert cfg("one_fifth", c=1.0).validate() and cfg("self_adaptive", sigma=0.9, sigma_max=0.5).validate()


def test_defaults_unchanged():
    m = Config().mutation
    assert (m.schedule, m.sigma, m.sigma_min, m.gamma) == ("constant", 0.2, 0.01, 0.99)
    assert math.isnan(run(cfg("constant")).history.stats[-1].sigma_lo)


def test_old_stats_csv_loads_and_new_columns_roundtrip(tmp_path):
    h = run(cfg("self_adaptive")).history
    write_stats_csv(tmp_path / "s.csv", h.stats)
    back = read_stats_csv(tmp_path / "s.csv")
    assert back[-1].sigma_hi == pytest.approx(h.stats[-1].sigma_hi)
    lines = (tmp_path / "s.csv").read_text().splitlines()
    cols = lines[0].split(",")
    keep = [i for i, c in enumerate(cols) if c not in ("sigma_lo", "sigma_hi")]
    (tmp_path / "old.csv").write_text("\n".join(",".join(r.split(",")[i] for i in keep) for r in lines))
    old = read_stats_csv(tmp_path / "old.csv")
    assert len(old) == len(h.stats) and math.isnan(old[0].sigma_lo)


def test_rq8_preset_valid():
    exp = load_experiment(Path(__file__).resolve().parents[1] / "presets" / "rq8_adaptive_sigma.json")
    assert exp.validate() == [] and exp.runs == 30 and exp.budget == 20000 and len(exp.variants) == 4
    assert [exp.variant_config(v, 0).mutation.schedule for v in exp.variants] == [
        "constant", "exponential", "self_adaptive", "one_fifth"]
