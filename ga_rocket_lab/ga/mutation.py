"""Mutation operators and the sigma schedule (SPEC 3.4)."""

from __future__ import annotations

import math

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


def resolve_tau(cfg: MutationCfg, n_genes: int) -> float:
    """Learning rate of the self-adaptive sigma: cfg.tau, or 1/sqrt(n) when tau = 0 (Schwefel's recommendation)."""
    return cfg.tau if cfg.tau > 0 else 1.0 / math.sqrt(max(1, n_genes))


def clamp_sigma(cfg: MutationCfg, sigma):
    return np.clip(sigma, cfg.sigma_min, cfg.sigma_max)


def self_adapt_sigma(parent_sigma: np.ndarray, rng: np.random.Generator, cfg: MutationCfg, n_genes: int) -> np.ndarray:
    """Uncorrelated log-normal step-size mutation: sigma' = sigma * exp(tau * N(0, 1)), clamped to [sigma_min, sigma_max]."""
    tau = resolve_tau(cfg, n_genes)
    return clamp_sigma(cfg, parent_sigma * np.exp(tau * rng.standard_normal(parent_sigma.shape)))


def one_fifth_update(sigma: float, success_rate: float, cfg: MutationCfg) -> float:
    """Rechenberg's 1/5 rule: more than 20 % successful offspring -> larger steps pay off (sigma / c), else shrink (sigma * c)."""
    new = sigma / cfg.c if success_rate > 0.2 else sigma * cfg.c
    return float(clamp_sigma(cfg, new))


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
           init_scale: float, sigma: float | np.ndarray | None = None) -> np.ndarray:
    """`sigma` overrides the schedule: a float (global) or an (n, 1) array (one step size per row, self-adaptive)."""
    if sigma is None:
        sigma = sigma_at(cfg, gen, max_generations)
    out = MUTATION[cfg.method].fn(pop, rng, cfg, sigma, init_scale)
    if cfg.clip is not None:
        out = np.clip(out, -cfg.clip, cfg.clip)
    return out
