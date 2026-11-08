"""Rastrigin function (headless benchmark; fitness = -f(x), maximised)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..sim.snapshot import Snapshot
from .base import EvalResult


class Rastrigin:
    name = "rastrigin"
    solved_threshold: float | None = None
    init_scale = 5.12 / 3.0  # so that uniform_reset (r = 3 * init_scale) covers [-5.12, 5.12]

    def __init__(self, dim: int = 10):
        self.n_genes = dim

    @staticmethod
    def f(x: np.ndarray) -> np.ndarray:
        return 10.0 * x.shape[-1] + np.sum(x * x - 10.0 * np.cos(2 * np.pi * x), axis=-1)

    def init_population(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-5.12, 5.12, size=(size, self.n_genes))

    def evaluate(self, genomes: np.ndarray, episode_seeds: list[int],
                 on_step: Callable[[Snapshot], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> EvalResult:
        fit = -self.f(genomes)
        return EvalResult(fit, len(genomes) * len(episode_seeds), len(genomes) * len(episode_seeds),
                          np.full(len(genomes), -1, dtype=np.int64))

    def score_genome(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None) -> float:
        return float(-self.f(genome))

    def gene_groups(self) -> list[np.ndarray] | None:
        return None
