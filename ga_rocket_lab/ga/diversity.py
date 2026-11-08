"""Population diversity measures (SPEC 3.8)."""

from __future__ import annotations

import numpy as np


def mean_gene_std(pop: np.ndarray) -> float:
    if len(pop) < 2:
        return float("nan")
    return float(pop.std(axis=0).mean())


def mean_pairwise_distance(pop: np.ndarray, rng: np.random.Generator, max_pairs: int = 200) -> float:
    p = len(pop)
    if p < 2:
        return float("nan")
    i = rng.integers(0, p, size=max_pairs)
    j = rng.integers(0, p - 1, size=max_pairs)
    j = j + (j >= i)  # guarantees j != i
    return float(np.linalg.norm(pop[i] - pop[j], axis=1).mean())
