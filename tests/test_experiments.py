from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ga_rocket_lab.experiments.runner import (Experiment, ExperimentRunner, Variant, load_experiment, load_results)
from ga_rocket_lab.experiments.stats import (best_so_far, cliffs_delta, holm, pairwise_tests, summarize_variant)


def test_holm_known_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5]) == [0.5]
    assert max(holm([0.9, 0.8, 0.7])) <= 1.0


def test_cliffs_delta_and_pairwise():
    a, b = np.arange(10, 20, dtype=float), np.arange(0, 10, dtype=float)
    assert cliffs_delta(a, b) == 1.0 and cliffs_delta(b, a) == -1.0 and cliffs_delta(a, a) == 0.0
    res = pairwise_tests({"hi": a, "lo": b, "same": a + 0.5})
    by = {(r.a, r.b): r for r in res}
    assert by[("hi", "lo")].p_holm < 0.05 and "hi better" in by[("hi", "lo")].verdict
    assert by[("hi", "same")].p_holm >= 0.05


def test_summary_on_synthetic_data():
    rs = [{"final_score": s, "solved": s >= 200, "episodes_to_solve": 1000 + i if s >= 200 else None, "time_s": 10.0}
          for i, s in enumerate([100.0, 250.0, 300.0, 50.0])]
    s = summarize_variant("v", rs)
    assert s.runs == 4 and s.mean == pytest.approx(175.0) and s.median == pytest.approx(175.0)
    assert s.min == 50 and s.max == 300 and s.success_rate == pytest.approx(0.5)
    assert s.mean_episodes_to_solve == pytest.approx(1001.5) and s.mean_time_s == 10.0
    assert s.std == pytest.approx(np.std([100, 250, 300, 50], ddof=1))
    assert summarize_variant("r", [{"final_score": -3.0, "solved": None, "time_s": 1}]).success_rate is None


def test_best_so_far_ignores_nan():
    out = best_so_far(np.array([np.nan, 1.0, np.nan, 0.5, 3.0]))
    assert math.isnan(out[0]) and list(out[1:]) == [1.0, 1.0, 1.0, 3.0]


def make_exp(**kw) -> Experiment:
    base = {"problem": {"name": "rastrigin", "dim": 5}, "population_size": 20, "elitism": 2,
            "evaluation": {"val_every": 5, "val_episodes": 1, "final_episodes": 10}}
    return Experiment("t", base, runs=3, budget_mode="episodes", budget=1000,
                      variants=[Variant("A", {"selection.method": "roulette"}), Variant("B", {"elitism": 0}),
                                Variant("C-K2", {"evaluation.episodes_per_eval": 2})], **kw)


def test_budget_in_episodes_is_respected_within_a_generation():
    exp = make_exp()
    for v in exp.variants:
        cfg = exp.variant_config(v, 0)
        per_gen = cfg.population_size * cfg.evaluation.episodes_per_eval
        total = cfg.max_generations * per_gen
        assert exp.budget <= total < exp.budget + per_gen
        assert cfg.target_fitness is None and cfg.stagnation_generations is None
    assert exp.variant_config(exp.variants[2], 0).max_generations == 25  # K=2 -> 40 evals/gen
    exp.budget_mode, exp.budget = "generations", 7
    assert exp.variant_config(exp.variants[0], 0).max_generations == 7


def test_experiment_roundtrip_and_validation(tmp_path):
    exp = make_exp()
    p = tmp_path / "e.json"
    p.write_text(json.dumps(exp.to_dict()))
    assert load_experiment(p).to_dict() == exp.to_dict()
    exp.variants.append(Variant("bad", {"nope.key": 1}))
    assert exp.validate()


def test_runner_end_to_end_and_analysis(tmp_path):
    from ga_rocket_lab.experiments.report import analyze

    exp = make_exp()
    prog = []
    r = ExperimentRunner(exp, workers=2, out_root=tmp_path, progress=prog.append)
    out = r.run()
    assert prog[-1].done == 9 == exp.total_runs()
    res = load_results(out)
    assert {k: len(v) for k, v in res.items()} == {"A": 3, "B": 3, "C-K2": 3}
    for rs in res.values():
        for x in rs:
            assert exp.budget <= x["episodes"] < exp.budget + 40
    assert (out / "runs" / "A" / "1000" / "stats.csv").exists()
    paths = analyze(out)
    for name in ("summary.csv", "pairwise_tests.csv", "summary.md", "boxplot.png", "convergence.png", "experiment.json"):
        assert (out / name).exists(), name
    assert "Kruskal" in (out / "summary.md").read_text(encoding="utf-8")
    # rerunning the same folder skips finished runs
    r2 = ExperimentRunner(exp, workers=2, out_dir=out)
    r2.run()
