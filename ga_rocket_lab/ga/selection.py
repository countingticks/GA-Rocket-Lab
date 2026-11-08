"""Parent selection operators (SPEC 3.2). All are vectorised: they return `n` indices into the population."""

from __future__ import annotations

import numpy as np

from ..config import SelectionCfg
from .spec import OperatorSpec, ParamSpec


def roulette(fitness: np.ndarray, n: int, rng: np.random.Generator, cfg: SelectionCfg) -> np.ndarray:
    f = np.asarray(fitness, dtype=np.float64)
    spread = f.max() - f.min()
    eps = 1e-9 + 1e-3 * spread
    w = f - f.min() + eps
    return rng.choice(len(f), size=n, p=w / w.sum())


def rank(fitness: np.ndarray, n: int, rng: np.random.Generator, cfg: SelectionCfg) -> np.ndarray:
    p_size = len(fitness)
    order = np.argsort(fitness, kind="stable")  # ascending: order[0] is the worst
    r = np.empty(p_size)
    r[order] = np.arange(p_size)
    s = cfg.s
    if p_size == 1:
        return np.zeros(n, dtype=np.int64)
    p = (2 - s) / p_size + 2 * r * (s - 1) / (p_size * (p_size - 1))
    return rng.choice(p_size, size=n, p=p / p.sum())


def tournament(fitness: np.ndarray, n: int, rng: np.random.Generator, cfg: SelectionCfg) -> np.ndarray:
    cand = rng.integers(0, len(fitness), size=(n, cfg.k))
    winner = np.argmax(np.asarray(fitness)[cand], axis=1)
    return cand[np.arange(n), winner]


def truncation(fitness: np.ndarray, n: int, rng: np.random.Generator, cfg: SelectionCfg) -> np.ndarray:
    m = max(1, int(np.ceil(cfg.tau * len(fitness))))
    top = np.argsort(-np.asarray(fitness), kind="stable")[:m]
    return top[rng.integers(0, m, size=n)]


def random_select(fitness: np.ndarray, n: int, rng: np.random.Generator, cfg: SelectionCfg) -> np.ndarray:
    return rng.integers(0, len(fitness), size=n)


SELECTION: dict[str, OperatorSpec] = {
    "roulette": OperatorSpec(
        "roulette", "Roulette wheel",
        "Picks parents with probability proportional to fitness (shifted so the worst is almost zero).", roulette),
    "rank": OperatorSpec(
        "rank", "Linear rank",
        "Picks parents by rank instead of raw fitness, so huge fitness gaps do not dominate.", rank,
        (ParamSpec("s", "s", 1.0, 2.0, 1.7, 0.1, False, "Selection pressure: 1 = uniform, 2 = maximal."),)),
    "tournament": OperatorSpec(
        "tournament", "Tournament",
        "Draws k random individuals and the best of them becomes a parent.", tournament,
        (ParamSpec("k", "k", 2, 10, 3, 1, True, "Tournament size: larger k means stronger selection pressure."),)),
    "truncation": OperatorSpec(
        "truncation", "Truncation",
        "Parents are drawn uniformly from the best fraction tau of the population.", truncation,
        (ParamSpec("tau", "τ", 0.1, 0.9, 0.3, 0.05, False, "Fraction of the population allowed to reproduce."),)),
    "random": OperatorSpec(
        "random", "Random (no pressure)",
        "Parents are drawn uniformly: no selection pressure at all (control).", random_select),
}
