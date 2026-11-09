"""Common base for Gymnasium control tasks controlled by an MLP genome."""

from __future__ import annotations

import math
from typing import Callable

import gymnasium as gym
import numpy as np

from ..config import Config
from ..nn.mlp import MLP
from ..sim.parallel import EvalPool, resolve_workers
from ..sim.population_runner import Group, Lockstep
from ..sim.snapshot import LANDED, Snapshot
from .base import EvalResult


class GymControlProblem:
    name = "gym"
    env_id = ""
    obs_dim = 0
    n_actions = 0
    solved_threshold: float | None = None
    PARALLEL_MIN_SEEDS = 32  # validation / final scoring uses the pool only for at least this many terrains
    max_score_chunk = 100  # environments used at once when scoring a single genome on many seeds

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mlp = MLP([self.obs_dim, *cfg.network.hidden, self.n_actions], cfg.network.activation)
        self.n_genes = self.mlp.n_genes
        self.init_scale = cfg.network.init_scale
        self._groups = self.mlp.gene_groups()
        self._envs: list = []
        self.workers = resolve_workers(cfg.evaluation.workers)  # >1: population evaluated on several processes
        self._pool: EvalPool | None = None

    # ---- to be provided by subclasses ----------------------------------------------------
    def make_env(self):
        return gym.make(self.env_id)

    def classify(self, env, obs: np.ndarray, term: bool, trunc: bool) -> int:
        raise NotImplementedError

    pad_fn = None  # optional callable(env) -> bool, "landed on the pad" (LunarLander)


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
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        for e in self._envs:
            e.close()
        self._envs = []

    def _run(self, genomes: np.ndarray, seeds: list[int], on_step=None, should_stop=None, episode: int = 0):
        envs = self.envs(len(genomes))
        for e in envs:
            self.prepare_env(e)
        run = Lockstep(envs, [Group(self.mlp, genomes)], self.classify, self.pad_fn)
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

    # ---- parallel path (no snapshots needed) ------------------------------------------------
    def _pool_ok(self, n_rows: int, on_step) -> bool:
        if self.workers <= 1 or n_rows < 2:
            return False
        if on_step is None:
            return True
        ok = getattr(on_step, "parallel_ok", None)  # a drawing sink opts in only while it draws nothing (Turbo)
        return bool(ok is not None and ok())

    def _get_pool(self) -> EvalPool:
        if self._pool is None:
            self._pool = EvalPool(self.cfg.to_dict(), self.workers)
        return self._pool

    def _rows_parallel(self, rows: list[tuple[np.ndarray, list[int]]], should_stop, on_done=None):
        weather = dict(getattr(self, "weather", None) or {}) or None
        tasks = [(np.ascontiguousarray(g, dtype=np.float64), s, weather) for g, s in rows]
        return self._get_pool().run_rows(tasks, should_stop, on_done)

    def _evaluate_parallel(self, genomes: np.ndarray, episode_seeds: list[int], should_stop) -> EvalResult:
        p, n_ep = len(genomes), len(episode_seeds)
        per = min(p, max(1, math.ceil(p * n_ep / (self.workers * 3))))  # ~3 tasks per worker: balance vs overhead
        rows, index = [], []
        for k, s in enumerate(episode_seeds):
            for lo in range(0, p, per):
                g = genomes[lo:lo + per]
                rows.append((g, [s] * len(g)))
                index.append((k, lo))
        res = self._rows_parallel(rows, should_stop)
        if res is None:
            return EvalResult(np.zeros(p), 0, 0, np.zeros(p, dtype=np.int64), np.zeros(p, dtype=bool), aborted=True)
        totals = np.zeros((n_ep, p))
        outcomes, pad, steps = np.zeros(p, dtype=np.int64), np.zeros(p, dtype=bool), 0
        for (k, lo), (tot, oc, pd, st, _) in zip(index, res):
            totals[k, lo:lo + len(tot)] = tot
            steps += st
            if k == 0:
                outcomes[lo:lo + len(tot)], pad[lo:lo + len(tot)] = oc, pd
        total = np.zeros(p)
        for k in range(n_ep):  # same accumulation order as the serial path
            total += totals[k]
        return EvalResult(total / n_ep, p * n_ep, steps, outcomes, pad)

    def evaluate(self, genomes: np.ndarray, episode_seeds: list[int],
                 on_step: Callable[[Snapshot], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> EvalResult:
        p = len(genomes)
        if self._pool_ok(p, on_step):
            return self._evaluate_parallel(genomes, episode_seeds, should_stop)
        total = np.zeros(p)
        steps = 0
        outcomes = np.zeros(p, dtype=np.int64)
        on_pad = np.zeros(p, dtype=bool)
        for k, s in enumerate(episode_seeds):
            run, aborted = self._run(genomes, [s] * p, on_step, should_stop, episode=k)
            total += run.total
            steps += run.env_steps
            if k == 0:
                outcomes = run.outcome.copy()
                on_pad = run.on_pad.copy()
            if aborted:
                return EvalResult(total / (k + 1), p * (k + 1), steps, outcomes, on_pad, aborted=True)
        return EvalResult(total / len(episode_seeds), p * len(episode_seeds), steps, outcomes, on_pad)

    def genome_episodes(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        """Run one genome on many seeds. Returns (rewards, outcomes), possibly truncated if stopped."""
        r, oc, _ = self._episodes_raw(genome, seeds, progress, should_stop)
        return r, oc

    def genome_episodes_full(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        """Like genome_episodes but returns (env rewards, outcomes, on_pad flags)."""
        return self._episodes_raw(genome, seeds, progress, should_stop)

    def _episodes_raw(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        rewards, outcomes, pads = [], [], []
        if len(seeds) >= self.PARALLEL_MIN_SEEDS and self._pool_ok(len(seeds), None):
            per = max(1, math.ceil(len(seeds) / (self.workers * 2)))
            chunks = [seeds[i:i + per] for i in range(0, len(seeds), per)]
            res = self._rows_parallel([(np.tile(genome, (len(c), 1)), c) for c in chunks], should_stop,
                                      (lambda n: progress(min(len(seeds), n * per), len(seeds))) if progress else None)
            if res is None:
                return np.array([]), np.array([], dtype=np.int64), np.array([], dtype=bool)
            return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]).astype(np.int64),
                    np.concatenate([r[2] for r in res]).astype(bool))
        for i in range(0, len(seeds), self.max_score_chunk):
            chunk = seeds[i:i + self.max_score_chunk]
            run, aborted = self._run(np.tile(genome, (len(chunk), 1)), chunk, None, should_stop)
            if aborted:
                break
            rewards.extend(run.total.tolist())
            outcomes.extend(run.outcome.tolist())
            pads.extend(run.on_pad.tolist())
            if progress:
                progress(len(rewards), len(seeds))
        return np.array(rewards), np.array(outcomes, dtype=np.int64), np.array(pads, dtype=bool)

    def score_and_pad(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None):
        """(mean env return, share of episodes that ended LANDED on the pad or None when the problem has no pad)."""
        r, oc, pad = self._episodes_raw(genome, seeds, progress, should_stop)
        if not len(r):
            return float("nan"), None
        rate = float((pad & (oc == LANDED)).mean()) if self.pad_fn is not None else None
        return float(r.mean()), rate

    def score_genome(self, genome: np.ndarray, seeds: list[int], progress=None, should_stop=None) -> float:
        r, _, _ = self._episodes_raw(genome, seeds, progress, should_stop)
        return float(r.mean()) if len(r) else float("nan")
