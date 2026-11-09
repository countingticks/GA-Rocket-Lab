"""On-pad outcome counter and backward-compatible loading (incl. configs saved by the removed pad-fitness option)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ga_rocket_lab.config import Config
from ga_rocket_lab.ga.history import GenerationStats, load_run, read_stats_csv, write_stats_csv
from ga_rocket_lab.problems.lunar_lander import LunarLander, on_pad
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


def test_evaluate_reports_on_pad():
    prob = LunarLander(Config.from_dict({"problem": {"name": "lunar_lander"}}))
    pop = prob.init_population(4, np.random.default_rng(0))
    res = prob.evaluate(pop, [5])
    assert res.on_pad is not None and res.on_pad.shape == (4,)
    assert not (res.on_pad & (res.outcomes != LANDED)).any()
    prob.close()


def test_obsolete_pad_fitness_keys_are_ignored():
    d = {"problem": {"name": "lunar_lander", "gravity": -9.0, "pad_fitness": True, "pad_bonus": 25, "pad_penalty": 5,
                     "pad_w_env": 0.5, "pad_w_dist": 3}}
    cfg = Config.from_dict(d)  # config.json of a run saved while the option existed
    assert cfg.problem.gravity == -9.0 and not cfg.validate()
    assert not hasattr(cfg.problem, "pad_fitness")
    assert Config.from_dict(json.loads(cfg.to_json())) == cfg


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


def test_run_records_on_pad(tmp_path):
    from ga_rocket_lab.session import RunSession

    cfg = Config.from_dict({"problem": {"name": "lunar_lander"}, "population_size": 6,
                            "max_generations": 2, "elitism": 1,
                            "evaluation": {"val_episodes": 2, "final_episodes": 10, "val_every": 1}})
    s = RunSession(cfg, root=tmp_path)
    while not s.done:
        s.run_generation()
    h = s.finish()
    assert 0.0 <= h.final_on_pad_rate <= h.final_landed_rate <= 1.0
    summ = json.loads((s.folder / "summary.json").read_text(encoding="utf-8"))
    assert "final_on_pad_rate" in summ
    assert load_run(s.folder).final_on_pad_rate == h.final_on_pad_rate


# ---- "solved" requires landings on the pad ----------------------------------------------------------------
def test_is_solved_criterion():
    from ga_rocket_lab.criteria import is_solved, pad_ok

    on = Config.from_dict({"problem": {"name": "lunar_lander"}})  # defaults: require_on_pad, 0.9
    assert on.evaluation.require_on_pad and on.evaluation.min_on_pad_rate == 0.9
    assert is_solved(on, 250.0, 0.93, 200.0) is True
    assert is_solved(on, 250.0, 0.90, 200.0) is True  # boundary counts
    assert is_solved(on, 250.0, 0.62, 200.0) is False  # score passes, pad rate does not
    assert is_solved(on, 150.0, 1.0, 200.0) is False
    assert is_solved(on, 250.0, None, 200.0) is False  # unknown pad rate cannot prove it
    assert is_solved(on, 250.0, 0.5, None) is None  # problem without a threshold
    off = on.with_overrides({"evaluation.require_on_pad": False})
    assert is_solved(off, 250.0, 0.1, 200.0) is True and pad_ok(off, None)
    other = Config.from_dict({"problem": {"name": "cartpole"}})
    assert is_solved(other, 480.0, None, 475.0) is True  # the pad rule only applies to LunarLander
    assert on.with_overrides({"evaluation.min_on_pad_rate": 1.5}).validate()


def test_engine_solved_uses_pad_rate(monkeypatch):
    from ga_rocket_lab.session import RunSession

    cfg = Config.from_dict({"problem": {"name": "lunar_lander"}, "population_size": 4, "max_generations": 1,
                            "evaluation": {"val_episodes": 2, "final_episodes": 10, "val_every": 1}})
    s = RunSession(cfg, save=False)
    for k in range(1):
        s.run_generation()
    prob = s.problem
    fake = (np.full(10, 250.0), np.full(10, LANDED), np.array([True] * 6 + [False] * 4))  # 60% on pad
    monkeypatch.setattr(prob, "genome_episodes_full", lambda *a, **k: fake)
    h = s.finish()
    assert h.final_score == 250.0 and h.final_on_pad_rate == 0.6 and h.solved is False
    st = s.engine.history.stats[-1]
    assert st.val_on_pad == st.val_on_pad  # validation recorded a pad rate (not NaN)


def test_engine_solved_when_rule_off(monkeypatch):
    from ga_rocket_lab.session import RunSession

    cfg = Config.from_dict({"problem": {"name": "lunar_lander"}, "population_size": 4, "max_generations": 1,
                            "evaluation": {"val_episodes": 2, "final_episodes": 10, "val_every": 1,
                                           "require_on_pad": False}})
    s = RunSession(cfg, save=False)
    s.run_generation()
    fake = (np.full(10, 250.0), np.full(10, LANDED), np.zeros(10, dtype=bool))
    monkeypatch.setattr(s.problem, "genome_episodes_full", lambda *a, **k: fake)
    assert s.finish().solved is True


# ---- max episode steps -------------------------------------------------------------------------------------
def test_max_steps_config_and_default():
    assert Config().evaluation.max_steps == 1000
    assert Config.from_dict({"evaluation": {"max_steps": 600}}).evaluation.max_steps == 600
    assert Config.from_dict({}).validate() == []
    assert Config.from_dict({"evaluation": {"max_steps": 100}}).validate()
    assert Config.from_dict({"evaluation": {"max_steps": 1200}}).validate()


class _Hover:
    """Stub policy (Gymnasium's heuristic with a constant hover height): the lander stays up instead of landing."""

    layers = (8, 4)

    def act(self, genomes, obs):
        out = []
        for x, y, vx, vy, ang, angw, *_ in obs:
            at = np.clip(x * 0.5 + vx, -0.4, 0.4)
            a_todo = (at - ang) * 0.5 - angw
            h_todo = (0.7 - y) * 0.5 - vy * 0.5
            out.append(3 if a_todo < -0.05 else 1 if a_todo > 0.05 else 2 if h_todo > max(abs(a_todo), 0.05) else 0)
        return np.array(out)


def _hover_run(max_steps: int, seed: int = 5):
    from ga_rocket_lab.sim.population_runner import Group, Lockstep

    prob = LunarLander(Config.from_dict({"problem": {"name": "lunar_lander"}, "evaluation": {"max_steps": max_steps}}))
    envs = prob.envs(1)
    prob.prepare_env(envs[0])
    run = Lockstep(envs, [Group(_Hover(), np.zeros((1, 1)))], prob.classify, prob.pad_fn)
    run.reset([seed])
    while run.step():
        pass
    return prob, run


def test_episode_stops_at_max_steps_with_timeout():
    from ga_rocket_lab.sim.snapshot import TIMEOUT

    prob, run = _hover_run(200)
    assert run.outcome[0] == TIMEOUT and run.end_step[0] == 200 and run.step_count == 200
    assert run.total[0] != 0.0 and not run.on_pad[0]  # reward collected so far is kept
    prob.close()


def test_default_limit_is_gymnasium_1000_and_limit_can_change_between_episodes():
    from ga_rocket_lab.sim.snapshot import TIMEOUT

    prob, run = _hover_run(1000)
    assert run.step_count > 200 and run.outcome[0] != 0
    prob.set_weather(max_steps=300)  # Champion mode: the Weather card changes the limit for the next landing
    env = prob.envs(1)[0]
    prob.prepare_env(env)
    from ga_rocket_lab.sim.population_runner import Group, Lockstep

    r2 = Lockstep([env], [Group(_Hover(), np.zeros((1, 1)))], prob.classify, prob.pad_fn)
    r2.reset([5])
    while r2.step():
        pass
    assert r2.step_count <= 300
    if r2.outcome[0] == TIMEOUT:
        assert r2.end_step[0] == 300
    prob.close()


# ---- champion selection (which validated individual is kept) --------------------------------------------------
def _cfg(require: bool, name: str = "lunar_lander") -> Config:
    return Config.from_dict({"problem": {"name": name}, "evaluation": {"require_on_pad": require, "min_on_pad_rate": 0.9}})


def test_champion_rule_lexicographic():
    from ga_rocket_lab.criteria import champion_better

    cfg = _cfg(True)
    assert champion_better(cfg, 210.0, 0.95, 260.0, 0.5)  # qualifying beats higher-scoring non-qualifying
    assert not champion_better(cfg, 260.0, 0.5, 210.0, 0.95)  # non-qualifying can't replace a qualifying one
    assert champion_better(cfg, 230.0, 0.5, 220.0, 0.1)  # same class (neither qualifies): higher score
    assert not champion_better(cfg, 210.0, 0.4, 220.0, 0.5)
    assert champion_better(cfg, 230.0, 0.9, 220.0, 1.0)  # same class (both qualify): higher score
    assert champion_better(cfg, 10.0, 0.0, -math.inf, math.nan)  # first candidate always becomes champion
    assert champion_better(cfg, 10.0, 0.95, 300.0, math.nan)  # unknown rate counts as non-qualifying


def test_champion_rule_flag_off_is_pure_score():
    from ga_rocket_lab.criteria import champion_better

    cfg = _cfg(False)
    assert champion_better(cfg, 260.0, 0.5, 210.0, 0.95)
    assert not champion_better(cfg, 210.0, 0.95, 260.0, 0.5)


def test_pad_champion_leaves_evolution_untouched():
    """The flag only changes which validated individual is kept: the GA's fitness trajectory is identical."""
    from ga_rocket_lab.session import RunSession

    def run(flag, tmp):
        cfg = Config.from_dict({"problem": {"name": "lunar_lander"}, "population_size": 6, "max_generations": 3,
                                "elitism": 1, "seed": 5,
                                "evaluation": {"val_episodes": 2, "final_episodes": 10, "val_every": 1,
                                               "require_on_pad": flag}})
        s = RunSession(cfg, root=tmp)
        while not s.done:
            s.run_generation()
        return s.finish()

    import tempfile
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        h1, h0 = run(True, a), run(False, b)
    for name in ("best", "mean", "median", "worst", "best_ever", "std"):
        assert h1.stats_array(name).tolist() == h0.stats_array(name).tolist()
    assert np.array_equal(h1.hall_array(), h0.hall_array())
    # the champion's validation on-pad rate is recorded
    assert h1.best_val_on_pad is not None and 0.0 <= h1.best_val_on_pad <= 1.0
    assert not math.isnan(h1.stats[-1].champ_val_on_pad)
