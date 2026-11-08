"""Mutation operators and the sigma schedule (SPEC 3.4)."""

from __future__ import annotations

import numpy as np

from ..config import MutationCfg
from .spec import OperatorSpec, ParamSpec

_RATE = ParamSpec("rate", "p_m", 0.0, 1.0, 0.05, 0.01, False, "Per-gene probability of being mutated.")
_SIGMA = ParamSpec("sigma", "σ", 0.001, 2.0, 0.2, 0.01, False, "Standard deviation of the Gaussian perturbation.")


def sigma_at(cfg: MutationCfg, gen: int, max_generations: int) -> float:
    """Current sigma according to the schedule for generation `gen`."""
    if cfg.schedule == "linear":
        frac = min(1.0, gen / max(1, max_generations))
        return cfg.sigma + (cfg.sigma_min - cfg.sigma) * frac
    if cfg.schedule == "exponential":
        return max(cfg.sigma_min, cfg.sigma * cfg.gamma ** gen)
    return cfg.sigma


def gaussian(pop, rng, cfg, sigma, init_scale):
    mask = rng.random(pop.shape) < cfg.rate
    return pop + mask * rng.normal(0.0, sigma, pop.shape)


def uniform_reset(pop, rng, cfg, sigma, init_scale):
    mask = rng.random(pop.shape) < cfg.rate
    r = 3.0 * init_scale
    return np.where(mask, rng.uniform(-r, r, pop.shape), pop)


def no_mutation(pop, rng, cfg, sigma, init_scale):
    return pop.copy()


MUTATION: dict[str, OperatorSpec] = {
    "gaussian": OperatorSpec("gaussian", "Gaussian", "Adds N(0, σ) noise to each gene with probability p_m.", gaussian, (_RATE, _SIGMA)),
    "uniform_reset": OperatorSpec(
        "uniform_reset", "Uniform reset", "Replaces a gene with a fresh random value with probability p_m.", uniform_reset, (_RATE,)),
    "none": OperatorSpec("none", "None", "No mutation.", no_mutation),
}


def mutate(pop: np.ndarray, rng: np.random.Generator, cfg: MutationCfg, gen: int, max_generations: int,
           init_scale: float) -> np.ndarray:
    sigma = sigma_at(cfg, gen, max_generations)
    out = MUTATION[cfg.method].fn(pop, rng, cfg, sigma, init_scale)
    if cfg.clip is not None:
        out = np.clip(out, -cfg.clip, cfg.clip)
    return out
