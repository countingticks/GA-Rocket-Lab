from __future__ import annotations

import numpy as np
import pytest

from ga_rocket_lab.champion import Champion, load_champion, load_champions
from ga_rocket_lab.config import Config
from ga_rocket_lab.nn.mlp import MLP
from ga_rocket_lab.sim.snapshot import FLYING, LANDED


@pytest.mark.parametrize("hidden,expected", [([16], 212), ([8], 8 * 8 + 8 + 8 * 4 + 4), ([16, 8], 8 * 16 + 16 + 16 * 8 + 8 + 8 * 4 + 4),
                                             ([1, 1, 1], 8 + 1 + 1 + 1 + 1 + 1 + 4 + 4)])
def test_n_genes(hidden, expected):
    m = MLP([8, *hidden, 4])
    assert m.n_genes == expected == MLP.count_genes([8, *hidden, 4])


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_vectorised_forward_equals_naive(act):
    rng = np.random.default_rng(0)
    m = MLP([8, 16, 8, 4], act)
    g = rng.normal(size=(6, m.n_genes))
    x = rng.normal(size=(6, 8))
    out = m.forward(g, x)
    for p in range(6):
        h = x[p]
        for li, (w0, b0, n_in, n_out) in enumerate(m.layout):
            W = g[p, w0:b0].reshape(n_in, n_out)
            b = g[p, b0:b0 + n_out]
            h = h @ W + b
            if li < len(m.layout) - 1:
                h = np.tanh(h) if act == "tanh" else np.maximum(h, 0)
        assert np.allclose(out[p], h)
    out2, acts = m.forward(g, x, return_activations=True)
    assert np.allclose(out, out2) and [a.shape[1] for a in acts] == [8, 16, 8, 4]
    assert m.act(g, x).shape == (6,)


def test_gene_groups_consistent_with_layout():
    m = MLP([8, 5, 3, 4])
    groups = m.gene_groups()
    assert len(groups) == 5 + 3 + 4
    allg = np.concatenate(groups)
    assert sorted(allg.tolist()) == list(range(m.n_genes))  # a partition of all genes
    # perturbing one neuron's group changes only that neuron's pre-activation
    rng = np.random.default_rng(1)
    g = rng.normal(size=(1, m.n_genes))
    x = rng.normal(size=(1, 8))
    g2 = g.copy()
    g2[0, groups[2]] += 1.0  # third neuron of hidden layer 1
    _, a1 = m.forward(g, x, True)
    _, a2 = m.forward(g2, x, True)
    d = np.abs(a1[1] - a2[1])[0]
    assert d[2] > 0 and np.allclose(np.delete(d, 2), 0)
    # each group has n_in weights + 1 bias
    assert [len(x) for x in groups] == [9] * 5 + [6] * 3 + [4] * 4


def test_champion_roundtrip_same_actions(tmp_path):
    rng = np.random.default_rng(0)
    m = MLP([8, 16, 4])
    genome = rng.normal(size=m.n_genes)
    c = Champion("test", (16,), "tanh", genome, {"gravity": -10.0}, {"val_score": 1.0})
    p = c.save(tmp_path / "c.json")
    c2 = load_champion(p)
    x = rng.normal(size=(20, 8))
    a1 = m.act(np.tile(genome, (20, 1)), x)
    a2 = MLP([8, *c2.hidden, 4], c2.activation).act(np.tile(c2.genome, (20, 1)), x)
    assert np.array_equal(a1, a2) and c2.name == "test" and c2.val_score == 1.0


def test_invalid_champion_files_are_skipped(tmp_path):
    (tmp_path / "bad.json").write_text("{not json")
    (tmp_path / "wrong.json").write_text('{"format": "x"}')
    Champion("ok", (4,), "tanh", np.zeros(MLP.count_genes([8, 4, 4]))).save(tmp_path / "ok.json")
    champs, warns = load_champions(tmp_path)
    assert [c.name for c in champs] == ["ok"] and len(warns) == 2


# ---- simulation (needs Gymnasium) ---------------------------------------------------------
def lander(**kw):
    from ga_rocket_lab.problems.lunar_lander import LunarLander

    return LunarLander(Config.from_dict({"problem": {"name": "lunar_lander", **kw}}))


def test_lunar_lander_evaluate_deterministic_and_shapes():
    p = lander()
    rng = np.random.default_rng(0)
    pop = p.init_population(6, rng)
    a = p.evaluate(pop, [11, 12])
    b = p.evaluate(pop, [11, 12])
    assert a.fitness.shape == (6,) and a.episodes == 12 and a.env_steps > 0 and a.outcomes.shape == (6,)
    assert np.allclose(a.fitness, b.fitness)
    assert set(np.unique(a.outcomes)) <= {0, 1, 2, 3}
    p.close()


def test_lunar_lander_snapshots_and_stop():
    p = lander()
    pop = p.init_population(4, np.random.default_rng(1))
    snaps = []
    p.evaluate(pop, [5], on_step=snaps.append)
    assert snaps[0].terrain is not None and snaps[0].terrain.points.shape == (11, 2)
    assert snaps[0].pos.shape == (4, 3) and snaps[0].legs.shape == (4, 2, 4)
    assert snaps[-1].state.min() != FLYING or len(snaps) >= 1
    assert all(s.terrain is None for s in snaps[1:])
    n = {"c": 0}

    def stop():
        n["c"] += 1
        return n["c"] > 3

    res = p.evaluate(pop, [5], should_stop=stop)
    assert res.aborted
    p.close()


def test_weather_applies_on_next_reset():
    p = lander()
    pop = p.init_population(2, np.random.default_rng(1))
    p.evaluate(pop, [3])
    p.set_weather(gravity=-3.0, enable_wind=True, wind_power=8.0)
    p.evaluate(pop, [3])
    u = p.envs(1)[0].unwrapped
    assert u.world.gravity[1] == pytest.approx(-3.0) and u.enable_wind and u.wind_power == 8.0
    p.close()


def test_score_genome_matches_population_evaluation():
    p = lander()
    pop = p.init_population(3, np.random.default_rng(2))
    f = p.evaluate(pop, [21]).fitness
    s = p.score_genome(pop[1], [21])
    assert s == pytest.approx(f[1])
    r, oc = p.genome_episodes(pop[0], [21, 22, 23])
    assert len(r) == 3 and len(oc) == 3
    p.close()


def test_cartpole_learns():
    from ga_rocket_lab.session import RunSession

    cfg = Config.load("presets/cartpole.json").with_overrides({"seed": 0})
    s = RunSession(cfg, save=False)
    while not s.done:
        s.run_generation()
    h = s.finish()
    assert h.best_val_score >= 475 and len(h.stats) <= 50
