"""Problem interface (SPEC 2.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from ..sim.snapshot import Snapshot


@dataclass
class EvalResult:
    fitness: np.ndarray  # (P,) mean reward over the episodes
    episodes: int
    env_steps: int
    outcomes: np.ndarray  # (P,) outcome code of the first episode (see sim.snapshot)
    on_pad: np.ndarray | None = None  # (P,) bool, landed on the pad in the first episode (None if not applicable)
    aborted: bool = False  # True when should_stop() interrupted the evaluation


class Problem(Protocol):
    name: str
    n_genes: int
    solved_threshold: float | None
    init_scale: float

    def init_population(self, size: int, rng: np.random.Generator) -> np.ndarray: ...

    def evaluate(
        self,
        genomes: np.ndarray,
        episode_seeds: list[int],
        on_step: Callable[[Snapshot], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> EvalResult: ...

    def score_genome(self, genome: np.ndarray, seeds: list[int],
                     progress: Callable[[int, int], None] | None = None,
                     should_stop: Callable[[], bool] | None = None) -> float:
        """Mean fitness of one genome over the given seeds (used for validation and the final score)."""
        ...

    def gene_groups(self) -> list[np.ndarray] | None: ...
