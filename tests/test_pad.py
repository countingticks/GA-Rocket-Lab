"""On-pad outcome, opt-in pad-aware fitness, config round-trip and backward-compatible loading."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ga_rocket_lab.config import Config
from ga_rocket_lab.ga.history import GenerationStats, load_run, read_stats_csv, write_stats_csv
from ga_rocket_lab.problems.lunar_lander import LunarLander, on_pad, pad_fitness
from ga_rocket_lab.sim.population_runner import Group, Lockstep
from ga_rocket_lab.sim.snapshot import CRASHED, LANDED
from ga_rocket_lab.nn.mlp import MLP


def fake_env(leg_xs, x1=-0.2, x2=0.2):
    legs = [SimpleNamespace(position=SimpleNamespace(x=x)) for x in leg_xs]
    return SimpleNamespace(unwrapped=SimpleNamespace(helipad_x1=x1, helipad_x2=x2, legs=legs))


def test_on_pad_detection():
    assert on_pad(fake_env([-0.1, 0.15]))
    assert not on_pad(fake_env([0.5, 0.9]))  # landed beside the pad
    assert not on_pad(fake_env([0.1, 0.3]))  # one leg over the edge


def test_lockstep_flags_on_pad_only_for_landed():
    class Env:  # lands (or crashes) on the first step
        def __init__(self, outcome_landed):
            self.landed = outcome_landed

        def reset(self, seed):
            return np.zeros(8), {}

        def step(self, a):
            return np.zeros(8), 0.0, True, False, {}

    m = MLP([8, 4, 4])
    envs = [Env(True), Env(True), Env(False)]
    outcomes = {0: LANDED, 1: LANDED, 2: CRASHED}
    pads = {0: True, 1: False, 2: True}
    seq = iter(range(3))
    classify = lambda env, o, t, tr: outcomes[envs.index(env)]  # noqa: E731
    run = Lockstep(envs, [Group(m, np.zeros((3, m.n_genes)))], classify, lambda env: pads[envs.index(env)])
    run.reset([0, 0, 0])
    run.step()
    assert run.on_pad.tolist() == [True, False, False]  # crashed individual never counts, even if "over the pad"


def test_pad_fitness_math():
    oc = np.array([LANDED, LANDED, CRASHED, LANDED])
    pad = np.array([True, False, True, True])
    total = np.array([100.0, 100.0, -100.0, 10.0])
    dist = np.array([0.5, 4.0, 2.0, 0.0])
    out = pad_fitness(total, oc, pad, dist, bonus=50.0, penalty=30.0)
    assert out.tolist() == [150.0, 70.0, -100.0, 60.0]
    out = pad_fitness(total, oc, pad, dist, w_env=2.0, bonus=50.0, penalty=30.0, w_dist=10.0)
    assert out.tolist() == [2 * 100 + 50 - 5, 200 - 30 - 40, -200 - 20, 20 + 50 - 0]
    # defaults with no bonus/penalty reproduce the env return exactly
    assert pad_fitness(total, oc, pad, dist, bonus=0.0, penalty=0.0).tolist() == total.tolist()


def test_pad_fitness_default_off_and_evaluate_unchanged():
    cfg = Config()
    assert cfg.problem.pad_fitness is False and cfg.problem.pad_bonus == 50.0 and cfg.problem.pad_penalty == 50.0
    prob = LunarLander(Config.from_dict({"problem": {"name": "lunar_lander"}}))
    pop = prob.init_population(4, np.random.default_rng(0))
    res = prob.evaluate(pop, [5])
    assert res.on_pad is not None and res.on_pad.shape == (4,)
    assert not (res.on_pad & (res.outcomes != LANDED)).any()
    # the fitness is the env return itself while the option is off
    t = np.arange(4.0)
    assert prob.shaped(t, res.outcomes, res.on_pad, np.ones(4)).tolist() == t.tolist()
    prob.close()


def test_pad_fitness_adds_to_training_fitness_only():
    base = Config.from_dict({"problem": {"name": "lunar_lander"}})
    shaped = base.with_overrides({"problem.pad_fitness": True, "problem.pad_bonus": 40.0, "problem.pad_penalty": 10.0,
                                  "problem.pad_w_env": 0.5, "problem.pad_w_dist": 2.0})
    a, b = LunarLander(base), LunarLander(shaped)
    pop = a.init_population(3, np.random.default_rng(1))
    fa, fb = a.evaluate(pop, [7]), b.evaluate(pop, [7])
    assert (fb.fitness != fa.fitness).any()
    # the pad-aware score of one genome, recomputed by hand from the same seed
    r, oc, pad = b.genome_episodes_full(pop[0], [7])
    assert b.score_genome(pop[0], [7], shaped=True) == pytest.approx(fb.fitness[0])
    assert fb.fitness[0] <= 0.5 * r[0] + 40.0 + 1e-9
    # score_genome (validation / final) stays the plain env return unless explicitly asked
    assert b.score_genome(pop[0], [7]) == pytest.approx(a.score_genome(pop[0], [7]))
    a.close()
    b.close()


def test_config_round_trip_and_old_config(tmp_path):
    cfg = Config.from_dict({"problem": {"name": "lunar_lander", "pad_fitness": True, "pad_bonus": 25, "pad_penalty": 5,
                                              "pad_w_env": 0.5, "pad_w_dist": 3}})
    again = Config.from_dict(json.loads(cfg.to_json()))
    assert again == cfg and again.problem.pad_fitness and again.problem.pad_bonus == 25.0
    assert (again.problem.pad_w_env, again.problem.pad_w_dist) == (0.5, 3.0)
    assert Config().problem.pad_w_env == 1.0 and Config().problem.pad_w_dist == 0.0
    old = Config.from_dict({"problem": {"name": "lunar_lander", "gravity": -9.0}})  # no pad keys (old config.json)
    assert old.problem.pad_fitness is False
    assert "problem.pad_fitness" in cfg.diff(old)
    with pytest.raises(ValueError):
        from ga_rocket_lab.config import apply_tweaks

        apply_tweaks(old, {"problem.pad_fitness": (False, True)})  # structural: not changeable mid-run
    p = Config.load("presets/pad_fitness.json")
    assert p.problem.pad_fitness and not p.validate()
    assert not Config.load("presets/default.json").problem.pad_fitness


def test_old_stats_csv_and_run_load(tmp_path):
    s = GenerationStats(0, 1, 1, 1, 1, 0, 1, float("nan"), 0, 0, 10, 100, 3, 1, 0, 0, 0.2, 1.0, on_pad=2)
    f = tmp_path / "stats.csv"
    write_stats_csv(f, [s])
    assert read_stats_csv(f)[0].on_pad == 2
    # an old file without the column loads with on_pad = 0
    text = f.read_text(encoding="utf-8").splitlines()
    cols = text[0].split(",")
    i = cols.index("on_pad")
    old = [",".join(v for j, v in enumerate(line.split(",")) if j != i) for line in text]
    f.write_text("\n".join(old) + "\n", encoding="utf-8")
    assert read_stats_csv(f)[0].on_pad == 0 and read_stats_csv(f)[0].landed == 3
    run = tmp_path / "run"
    run.mkdir()
    Config().save(run / "config.json")
    (run / "stats.csv").write_text("\n".join(old) + "\n", encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"name": "old", "final_score": 250.0, "solved": True}), encoding="utf-8")
    h = load_run(run)
    assert h.final_on_pad_rate is None and h.stats[0].on_pad == 0 and h.final_score == 250.0


def test_variant_summary_on_pad_rate():
    from ga_rocket_lab.experiments.stats import summarize_variant

    rs = [{"final_score": 250, "solved": True, "on_pad_rate": 0.5}, {"final_score": 240, "solved": True, "on_pad_rate": 0.7}]
    assert summarize_variant("v", rs).on_pad_rate == pytest.approx(0.6)
    assert summarize_variant("v", [{"final_score": 1.0, "solved": False}]).on_pad_rate is None


def test_run_records_on_pad_and_pad_fitness_flag(tmp_path):
    from ga_rocket_lab.session import RunSession

    cfg = Config.from_dict({"problem": {"name": "lunar_lander", "pad_fitness": True}, "population_size": 6,
                            "max_generations": 2, "elitism": 1,
                            "evaluation": {"val_episodes": 2, "final_episodes": 10, "val_every": 1}})
    s = RunSession(cfg, root=tmp_path)
    while not s.done:
        s.run_generation()
    h = s.finish()
    assert 0.0 <= h.final_on_pad_rate <= h.final_landed_rate <= 1.0
    summ = json.loads((s.folder / "summary.json").read_text(encoding="utf-8"))
    assert summ["pad_fitness"] is True and "final_on_pad_rate" in summ
    assert summ["fitness_weights"] == {"w_env": 1.0, "pad_bonus": 50.0, "pad_penalty": 50.0, "w_dist": 0.0}
    assert load_run(s.folder).final_on_pad_rate == h.final_on_pad_rate


def test_fitness_section_in_drawer():
    from ga_rocket_lab.ui.control_panel import fitness_formula

    assert fitness_formula(Config()) == "Fitness = env score (the standard LunarLander return)."
    cfg = Config.from_dict({"problem": {"pad_fitness": True, "pad_w_dist": 2, "pad_w_env": 0.5}})
    f = fitness_formula(cfg)
    assert "0.5 × env score" in f and "+ 50 on pad" in f and "− 50 off pad" in f and "distance" in f
