"""Persistent process pool that simulates blocks of rows (one genome + one seed per row) on several CPU cores.

Every row is an independent environment, so splitting the rows over processes cannot change a result: each worker
runs the same `Lockstep` + MLP code on its own envs and the parent reassembles the answers in a fixed order. Genomes
are sent as float64 (exactly what the serial path uses), which keeps the results bit-identical to the serial path.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Callable, Sequence

import numpy as np

_W: dict = {}  # per-process state of a pool worker


def resolve_workers(n: int) -> int:
    """0 = auto (cores - 1, at least 1); otherwise the requested count (at least 1)."""
    if n <= 0:
        return max(1, (os.cpu_count() or 2) - 1)
    return int(n)


def _init(cfg_dict: dict) -> None:
    from ..config import Config
    from ..problems.factory import build_problem

    cfg = Config.from_dict(cfg_dict).with_overrides({"evaluation.workers": 1})
    _W["prob"] = build_problem(cfg)


def _rows(task: tuple) -> tuple:
    genomes, seeds, weather = task
    prob = _W["prob"]
    if weather is not None:
        prob.set_weather(**weather)
    run, _ = prob._run(genomes, list(seeds))
    return run.total.copy(), run.outcome.copy(), run.on_pad.copy(), int(run.env_steps), os.getpid()


class EvalPool:
    """Lazily started, long-lived pool (spawn start method: the same on Windows and elsewhere)."""

    def __init__(self, cfg_dict: dict, workers: int):
        self.cfg_dict = cfg_dict
        self.workers = workers
        self._ex: ProcessPoolExecutor | None = None
        self.starts = 0  # how many times a pool was created (stays 1 while it is reused)
        self.pids: set[int] = set()

    def _executor(self) -> ProcessPoolExecutor:
        if self._ex is None:
            self._ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"),
                                           initializer=_init, initargs=(self.cfg_dict,))
            self.starts += 1
        return self._ex

    def run_rows(self, tasks: Sequence[tuple], should_stop: Callable[[], bool] | None = None,
                 on_done: Callable[[int], None] | None = None) -> list[tuple] | None:
        """Run tasks (genomes (n, G), seeds (n,), weather dict|None); results come back in task order.
        Returns None when `should_stop()` fired first."""
        ex = self._executor()
        futs: list[Future] = [ex.submit(_rows, t) for t in tasks]
        pending = set(futs)
        done_n = 0
        while pending:
            if should_stop is not None and should_stop():
                for f in futs:
                    f.cancel()
                return None
            done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()  # re-raise worker errors
                done_n += 1
                if on_done is not None:
                    on_done(done_n)
        out = [f.result() for f in futs]
        self.pids.update(r[4] for r in out)
        return out

    def close(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None
