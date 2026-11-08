"""Baseline search strategies (SPEC 3.7): random search and hill climbing.

Both are expressed as "population builders" so that they use the same lockstep evaluation and the same
equal-budget accounting (P evaluations per generation) as the GA.

Hill climbing note (see DECISIONS.md): the lockstep simulator evaluates a whole generation at once, so one
generation of hill climbing evaluates the current parent plus P-1 Gaussian-mutated copies of it on the same
seeds, and the parent is replaced by the best of them if that is at least as good as the parent
(a (1+lambda) hill climber with lambda = P-1; same mutation-only, no-crossover spirit as (1+1)).
"""

from __future__ import annotations

import numpy as np

from ..config import MutationCfg
from .mutation import sigma_at


def hill_climbing_population(parent: np.ndarray, size: int, rng: np.random.Generator, cfg: MutationCfg,
                             gen: int, max_generations: int) -> np.ndarray:
    pop = np.tile(parent, (size, 1))
    sigma = sigma_at(cfg, gen, max_generations)
    mask = rng.random(pop.shape) < cfg.rate
    noise = rng.normal(0.0, sigma, pop.shape)
    pop[1:] += (mask * noise)[1:]
    if cfg.clip is not None:
        pop = np.clip(pop, -cfg.clip, cfg.clip)
    return pop


def hill_climbing_update(pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
    """Return the new parent: best individual if it is at least as good as the (re-evaluated) parent at index 0."""
    best = int(np.argmax(fitness))
    return pop[best].copy() if fitness[best] >= fitness[0] else pop[0].copy()
