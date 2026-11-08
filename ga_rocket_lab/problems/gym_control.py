"""Common base for Gymnasium control tasks controlled by an MLP genome."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from ..config import Config
from ..nn.mlp import MLP
from ..sim.population_runner import Group, Lockstep
from ..sim.snapshot import Snapshot
from .base import EvalResult


class GymControlProblem:
    name = "gym"
    env_id = ""
    obs_dim = 0
    n_actions = 0
    solved_threshold: float | None = None
    max_score_chunk = 100  # environments used at once when scoring a single genome on many seeds

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mlp = MLP([self.obs_dim, *cfg.network.hidden, self.n_actions], cfg.network.activation)
        self.n_genes = self.mlp.n_genes
        self.init_scale = cfg.network.init_scale
        self._groups = self.mlp.gene_groups()
        self._envs: list = []

    # ---- to be provided by subclasses ----------------------------------------------------
    def make_env(self):
        return gym.make(self.env_id)

    def classify(self, env, obs: np.ndarray, term: bool, trunc: bool) -> int:
        raise NotImplementedError

    pad_fn = None  # optional callable(env) -> bool, "landed on the pad" (LunarLander)

    dist_fn = None  # optional callable(env) -> float, distance from the pad centre at the end of the episode

    def shaped(self, total: np.ndarray, outcome: np.ndarray, on_pad: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """Per-episode training fitness from the env return (default: unchanged)."""
        return total

    def prepare_env(self, env) -> None:
        """Hook called right before each reset (e.g. to apply weather)."""

    def make_snapshot(self, run: Lockstep, first: bool, episode: int) -> Snapshot | None:
        return None

    # ---- shared ---------------------------------------------------------------------------
    def gene_groups(self) -> list[np.ndarray] | None:
        return self._groups

    def init_population(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return self.mlp.init_population(size, rng, self.init_scale)

    def envs(self, n: int) -> list:
        while len(self._envs) < n:
            self._envs.append(self.make_env())
        return self._envs[:n]

    def close(self) -> None:
        for e in self._envs:
            e.close()
        self._envs = []

    def _run(self, genomes: np.ndarray, seeds: list[int], on_step=None, should_stop=None, episode: int = 0):
        envs = self.envs(len(genomes))
        for e in envs:
            self.prepare_env(e)
        run = Lockstep(envs, [Group(self.mlp, genomes)], self.classify, self.pad_fn, self.dist_fn)
        run.reset(seeds)
        aborted = False
        if on_step is not None:
            snap = self.make_snapshot(run, True, episode)
            if snap is not None:
                on_step(snap)
        want = getattr(on_step, "want", None)
        while run.step():
            if on_step is not None and (want is None or want() or not run.any_active):
                snap = self.make_snapshot(run, False, episode)
                if snap is not None:
                    on_step(snap)
            if should_stop is not None and should_stop():
                aborted = True
                break
        return run, aborted

    def evaluate(self, genomes: np.ndarray, episode_seeds: list[int],
                 on_step: Callable[[Snapshot], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> EvalResult:
        p = len(genomes)
        total = np.zeros(p)
        steps = 0
        outcomes = np.zeros(p, dtype=np.int64)
        on_pad = np.zeros(p, dtype=bool)
        for k, s in enumerate(episode_seeds):
            run, aborted = self._run(genomes, [s] * p, on_step, should_stop, episode=k)
            total += run.total
            if not aborted:
                total += self.shaped(run.total, run.outcome, run.on_pad, run.end_dist) - run.total
            steps += run.env_steps
            if k == 0:
                outcomes = run.outcome.copy()
                on_pad = run.on_pad.copy()
            if aborted:
                return EvalResult(total / (k + 1), p * (k + 1), steps, outcomes, on_pad, aborted=True)
        return EvalResult(total / len(episode_seeds), p * len(episode_seeds), steps, outcomes, on_pad)

    def genome_episodes(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        """Run one genome on many seeds. Returns (rewards, outcomes), possibly truncated if stopped."""
        r, oc, _, _ = self._episodes_raw(genome, seeds, progress, should_stop)
        return r, oc

    def genome_episodes_full(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        """Like genome_episodes but returns (env rewards, outcomes, on_pad flags)."""
        return self._episodes_raw(genome, seeds, progress, should_stop)[:3]

    def _episodes_raw(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        rewards, outcomes, pads, dists = [], [], [], []
        for i in range(0, len(seeds), self.max_score_chunk):
            chunk = seeds[i:i + self.max_score_chunk]
            run, aborted = self._run(np.tile(genome, (len(chunk), 1)), chunk, None, should_stop)
            if aborted:
                break
            rewards.extend(run.total.tolist())
            outcomes.extend(run.outcome.tolist())
            pads.extend(run.on_pad.tolist())
            dists.extend(run.end_dist.tolist())
            if progress:
                progress(len(rewards), len(seeds))
        return np.array(rewards), np.array(outcomes, dtype=np.int64), np.array(pads, dtype=bool), np.array(dists)

    def score_genome(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None,
                     shaped: bool = False) -> float:
        """Mean env return; with shaped=True the training fitness (env return + pad bonus/penalty)."""
        r, oc, pad, dist = self._episodes_raw(genome, seeds, progress, should_stop)
        if shaped and len(r):
            r = self.shaped(r, oc, pad, dist)
        return float(r.mean()) if len(r) else float("nan")
