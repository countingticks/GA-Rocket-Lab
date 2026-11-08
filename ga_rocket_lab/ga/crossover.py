"""Crossover operators for real-valued vectors (SPEC 3.3).

Each function takes parent matrices p1, p2 of shape (M, n) and returns two child matrices (M, n).
`gid` is a (n,) int array mapping each gene to its neuron group (used only by `neuron`).
"""

from __future__ import annotations

import numpy as np

from ..config import CrossoverCfg
from .spec import OperatorSpec, ParamSpec


def none(p1, p2, rng, cfg, gid):
    return p1.copy(), p2.copy()


def one_point(p1, p2, rng, cfg, gid):
    m, n = p1.shape
    if n < 2:
        return p1.copy(), p2.copy()
    cut = rng.integers(1, n, size=m)
    mask = np.arange(n)[None, :] >= cut[:, None]
    return np.where(mask, p2, p1), np.where(mask, p1, p2)


def two_point(p1, p2, rng, cfg, gid):
    m, n = p1.shape
    if n < 3:
        return one_point(p1, p2, rng, cfg, gid)
    a = rng.integers(1, n, size=m)
    b = rng.integers(1, n - 1, size=m)
    b = b + (b >= a)  # distinct from a, still in [1, n-1]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    idx = np.arange(n)[None, :]
    mask = (idx >= lo[:, None]) & (idx < hi[:, None])
    return np.where(mask, p2, p1), np.where(mask, p1, p2)


def uniform(p1, p2, rng, cfg, gid):
    swap = rng.random(p1.shape) < cfg.p_swap
    return np.where(swap, p2, p1), np.where(swap, p1, p2)


def arithmetic(p1, p2, rng, cfg, gid):
    a = rng.random((p1.shape[0], 1))
    return a * p1 + (1 - a) * p2, (1 - a) * p1 + a * p2


def blx(p1, p2, rng, cfg, gid):
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    d = hi - lo
    lo, hi = lo - cfg.alpha * d, hi + cfg.alpha * d
    c1 = lo + rng.random(p1.shape) * (hi - lo)
    c2 = lo + rng.random(p1.shape) * (hi - lo)
    return c1, c2


def sbx(p1, p2, rng, cfg, gid):
    u = rng.random(p1.shape)
    e = 1.0 / (cfg.eta + 1.0)
    beta = np.where(u <= 0.5, (2 * u) ** e, (1.0 / (2 * (1 - u) + 1e-12)) ** e)
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    apply = rng.random(p1.shape) < 0.5
    return np.where(apply, c1, p1), np.where(apply, c2, p2)


def neuron(p1, p2, rng, cfg, gid):
    n_groups = int(gid.max()) + 1
    swap = (rng.random((p1.shape[0], n_groups)) < 0.5)[:, gid]
    return np.where(swap, p2, p1), np.where(swap, p1, p2)


CROSSOVER: dict[str, OperatorSpec] = {
    "none": OperatorSpec("none", "None (mutation only)", "Children are copies of their parents; only mutation creates variation.", none),
    "one_point": OperatorSpec("one_point", "One-point", "Cuts both parents at one random point and swaps the tails.", one_point),
    "two_point": OperatorSpec("two_point", "Two-point", "Swaps the segment between two random cut points.", two_point),
    "uniform": OperatorSpec(
        "uniform", "Uniform", "Each gene is swapped between the parents with probability p_swap.", uniform,
        (ParamSpec("p_swap", "p_swap", 0.0, 1.0, 0.5, 0.05, False, "Per-gene probability of swapping."),)),
    "arithmetic": OperatorSpec("arithmetic", "Arithmetic", "Children are random weighted averages of the two parents.", arithmetic),
    "blx": OperatorSpec(
        "blx", "BLX-α", "Each child gene is sampled uniformly from the parents' interval widened by alpha.", blx,
        (ParamSpec("alpha", "α", 0.0, 1.0, 0.5, 0.05, False, "How far beyond the parents' interval to explore."),)),
    "sbx": OperatorSpec(
        "sbx", "SBX", "Simulated Binary Crossover: children are spread around the parents like in binary crossover.", sbx,
        (ParamSpec("eta", "η", 1.0, 30.0, 15.0, 1.0, False, "Distribution index: larger values keep children closer to parents."),)),
    "neuron": OperatorSpec(
        "neuron", "Neuron-wise",
        "Swaps whole neurons (incoming weights + bias) so useful feature detectors stay intact.", neuron),
}


def crossover_pairs(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator, cfg: CrossoverCfg,
                    gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the configured crossover with probability cfg.rate per pair; other pairs are copied."""
    if cfg.method == "none":
        return p1.copy(), p2.copy()
    c1, c2 = CROSSOVER[cfg.method].fn(p1, p2, rng, cfg, gid)
    do = (rng.random(p1.shape[0]) < cfg.rate)[:, None]
    return np.where(do, c1, p1), np.where(do, c2, p2)
