"""Lockstep simulation of many environments, each controlled by its own genome (SPEC 5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..nn.mlp import MLP
from .snapshot import FLYING, LANDED


@dataclass
class Group:
    """A block of consecutive environments controlled by genomes of the same network architecture."""

    mlp: MLP
    genomes: np.ndarray  # (count, n_genes)


class Lockstep:
    """Steps `len(envs)` environments in lockstep. Environments of finished individuals are no longer stepped."""

    def __init__(self, envs: Sequence, groups: Sequence[Group],
                 classify: Callable[[object, np.ndarray, bool, bool], int],
                 pad_fn: Callable[[object], bool] | None = None,
                 dist_fn: Callable[[object], float] | None = None):
        self.envs = list(envs)
        self.groups = list(groups)
        self.classify = classify
        self.pad_fn = pad_fn  # called for landed individuals: True when they rest on the pad
        self.dist_fn = dist_fn  # called when an individual ends: distance of the lander from the pad centre
        self.n = len(self.envs)
        counts = [g.genomes.shape[0] for g in self.groups]
        if sum(counts) != self.n:
            raise ValueError("number of genomes must equal number of environments")
        self.bounds = np.concatenate([[0], np.cumsum(counts)])
        obs_dim = self.groups[0].mlp.layers[0]
        self.obs = np.zeros((self.n, obs_dim))
        self.active = np.zeros(self.n, dtype=bool)
        self.total = np.zeros(self.n)
        self.outcome = np.full(self.n, FLYING, dtype=np.int64)
        self.on_pad = np.zeros(self.n, dtype=bool)
        self.end_dist = np.zeros(self.n)
        self.action = np.zeros(self.n, dtype=np.int64)
        self.end_step = np.full(self.n, -1, dtype=np.int64)
        self.step_count = 0
        self.env_steps = 0

    def reset(self, seeds: Sequence[int]) -> None:
        for i, env in enumerate(self.envs):
            self.obs[i] = env.reset(seed=int(seeds[i]))[0]
        self.active[:] = True
        self.total[:] = 0.0
        self.outcome[:] = FLYING
        self.on_pad[:] = False
        self.end_dist[:] = 0.0
        self.action[:] = 0
        self.end_step[:] = -1
        self.step_count = 0

    @property
    def any_active(self) -> bool:
        return bool(self.active.any())

    def step(self) -> bool:
        """Advance every active environment by one step. Returns True while some individual is still flying."""
        idx = np.flatnonzero(self.active)
        if idx.size == 0:
            return False
        for gi, g in enumerate(self.groups):
            lo, hi = self.bounds[gi], self.bounds[gi + 1]
            sel = idx[(idx >= lo) & (idx < hi)]
            if sel.size:
                self.action[sel] = g.mlp.act(g.genomes[sel - lo], self.obs[sel])
        self.step_count += 1
        for i in idx:
            env = self.envs[i]
            o, r, term, trunc, _ = env.step(int(self.action[i]))
            self.obs[i] = o
            self.total[i] += r
            if term or trunc:
                self.active[i] = False
                self.outcome[i] = self.classify(env, o, term, trunc)
                if self.dist_fn is not None:
                    self.end_dist[i] = float(self.dist_fn(env))
                if self.pad_fn is not None and self.outcome[i] == LANDED:
                    self.on_pad[i] = bool(self.pad_fn(env))
                self.end_step[i] = self.step_count
        self.env_steps += idx.size
        return bool(self.active.any())
