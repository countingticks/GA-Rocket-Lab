"""GA engine: generation loop, statistics, hall of fame, validation and parameter control (SPEC 3)."""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from ..config import Config, apply_tweaks, is_tweakable
from ..criteria import champion_better, is_solved, needs_pad
from ..problems.base import Problem
from ..sim.snapshot import CRASHED, LANDED, OUT_OF_BOUNDS, TIMEOUT, Snapshot
from . import baselines
from .crossover import crossover_pairs
from .diversity import mean_gene_std, mean_pairwise_distance
from .history import ConfigChange, GenerationStats, RunHistory
from .mutation import mutate, one_fifth_update, self_adapt_sigma, sigma_at
from .selection import SELECTION

VAL_SEED_BASE = 1_000_000
FINAL_SEED_BASE = 1_100_000
CHAMPION_SEED_BASE = 2_000_000


def episode_seed(run_seed: int, gen: int, k: int) -> int:
    """Deterministic training-episode seed in [0, 999_999]."""
    return int(np.random.SeedSequence([run_seed, gen, k]).generate_state(1)[0] % 1_000_000)


def val_seeds(n: int) -> list[int]:
    return [VAL_SEED_BASE + i for i in range(n)]


def final_seeds(n: int) -> list[int]:
    return [FINAL_SEED_BASE + i for i in range(n)]


class Engine:
    """Holds the evolving population. Call `run_generation()` repeatedly, then `finalize()`."""

    def __init__(self, cfg: Config, problem: Problem, history: RunHistory | None = None):
        errors = cfg.validate()
        if errors:
            raise ValueError("; ".join(errors))
        self.cfg = cfg
        self.problem = problem
        self.history = history or RunHistory(config=cfg)
        self.rng = np.random.Generator(np.random.PCG64(cfg.seed))
        self.gen = 0  # index of the next generation to evaluate
        self.pop: np.ndarray | None = None
        self.fitness: np.ndarray | None = None
        self.outcomes: np.ndarray | None = None  # per-individual outcome / on-pad flag of the last evaluation
        self.on_pad: np.ndarray | None = None
        self._carry: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None  # elites' (fitness, outcome, on_pad)
        self.n_elite_now = 0  # how many leading rows of `pop` are elites carried over unchanged
        # adaptive sigma (schedules "self_adaptive" / "one_fifth"); kept next to the genome, never inside it
        self.sigmas: np.ndarray | None = None  # self_adaptive: one sigma per row of `pop`
        self.sigma_global: float | None = None  # one_fifth: the current global sigma
        self._parent_fit: np.ndarray | None = None  # one_fifth: best-parent fitness of every child of the last breeding
        self._succ = self._trials = self._win_gens = 0  # one_fifth: success counters of the current window
        self.parent: np.ndarray | None = None  # hill climbing
        # restart on stagnation (cfg.restart); counters are relative to the last restart
        self._rs_best = -math.inf  # best criterion value (validation score, or best fitness) since the last restart
        self._rs_improve_gen = 0  # generation of the last improvement of that value (or of the last restart)
        self._rs_last = -10**9  # generation at which the population was last re-seeded
        self._rs_due = False  # a restart was decided after the last generation; applied when breeding the next one
        self._rs_flag = False  # the generation about to be recorded starts with a re-seeded population
        self._pop_ready = False
        # island model (cfg.islands): islands are contiguous blocks of `pop`; every block starts with its elites.
        # With a single island none of this is used and the code paths above run unchanged.
        self.n_isl = cfg.n_islands
        sizes = cfg.island_sizes()
        self.isl_bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        self.isl_elite = [0] * self.n_isl  # elites at the head of every island block of the current population
        self.isl_sigma: list[float | None] = [None] * self.n_isl  # one_fifth: global sigma of every island
        self._isl_parent_fit: list[np.ndarray | None] = [None] * self.n_isl
        self._isl_win = [[0, 0, 0] for _ in range(self.n_isl)]  # one_fifth: [successes, trials, generations] per island
        self._isl_rs_best = [-math.inf] * self.n_isl
        self._isl_rs_improve = [0] * self.n_isl
        self._isl_rs_last = [-10**9] * self.n_isl
        self._isl_rs_due = [False] * self.n_isl
        self._carry_rows: np.ndarray | None = None  # island model: rows of `pop` that are carried (not simulated) elites
        self._mig_flag = False  # the generation about to be recorded starts right after a migration
        self._best_head = -1  # row of the previous generation's best elite (island model)
        self.row_island = np.repeat(np.arange(self.n_isl), sizes)  # island index of every row of `pop`
        # what the scene shows this generation (island model): island of each shown individual, role (0 crowd, 1 elite,
        # 2 best) and the genome of the best elite
        self.shown: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None
        self.best_ever = -math.inf
        self.last_improve_gen = 0
        self.best_val = -math.inf
        self.best_val_genome: np.ndarray | None = None
        self.best_val_pad = math.nan  # validation on-pad rate of the champion
        self.last_val_gen = -1
        self.last_val_pad = math.nan
        self.evals_total = 0
        self.env_steps_total = 0
        self.active_time = 0.0
        self.paused_time = 0.0  # advanced by the caller while paused so wall time excludes pauses
        self.done = False
        self.stop_reason: str | None = None
        self._pending: Config | None = None
        # called once the population of a generation is built: (gen, n_elite_now, pop)
        self.on_population_ready: Callable[[int, int, np.ndarray], None] | None = None
        groups = problem.gene_groups()
        gid = np.arange(problem.n_genes)
        if groups:
            for j, idx in enumerate(groups):
                gid[idx] = j
        self.gid = gid

    # ---- parameter control ------------------------------------------------------------------
    def set_pending(self, new_cfg: Config) -> dict:
        """Schedule a config for the next generation. Only tweakable keys may differ from the current config."""
        diff = self.cfg.diff(new_cfg)
        locked = [k for k in diff if not is_tweakable(k)]
        if locked:
            raise ValueError(f"These settings cannot change after Start: {', '.join(locked)}")
        errors = new_cfg.validate()
        if errors:
            raise ValueError("; ".join(errors))
        self._pending = new_cfg if diff else None
        return diff

    def _apply_pending(self, first_gen: int) -> None:
        if self._pending is None:
            return
        changes = self.cfg.diff(self._pending)
        self._pending = None
        if not changes:
            return
        changes = {k: v for k, v in changes.items() if is_tweakable(k)}
        self.cfg = apply_tweaks(self.cfg, changes)
        self.history.changes.append(ConfigChange(first_gen, changes))

    # ---- population construction ---------------------------------------------------------
    def _prepare_population(self) -> None:
        cfg, g = self.cfg, self.gen
        p = cfg.population_size
        if cfg.algorithm == "random_search":
            self.pop = self.problem.init_population(p, self.rng)
            self.n_elite_now = 0
        elif cfg.algorithm == "hill_climbing":
            if self.parent is None:
                self.parent = self.problem.init_population(1, self.rng)[0]
            self.pop = baselines.hill_climbing_population(self.parent, p, self.rng, cfg.mutation, g, cfg.max_generations)
            self.n_elite_now = 1
        elif g == 0:
            self.pop = self.problem.init_population(p, self.rng)
            self.n_elite_now = 0
            self.sigmas = self.sigma_global = None
            self.isl_elite = [0] * self.n_isl
            self._sync_sigmas()
        else:
            self._breed()
        self._pop_ready = True

    @property
    def _schedule(self) -> str:
        return self.cfg.mutation.schedule if self.cfg.algorithm == "ga" else "constant"

    def _sync_sigmas(self) -> None:
        """Make sure the adaptive state matches the current schedule/population (first use, or a tweak made mid-run)."""
        sched, m = self._schedule, self.cfg.mutation
        if sched == "self_adaptive":
            if self.sigmas is None or len(self.sigmas) != len(self.pop):
                self.sigmas = np.full(len(self.pop), m.sigma)
        elif sched == "one_fifth" and self.sigma_global is None:
            self.sigma_global = m.sigma
        if sched == "one_fifth" and self.n_isl > 1:
            self.isl_sigma = [m.sigma if x is None else x for x in self.isl_sigma]

    def _breed(self) -> None:
        cfg, g = self.cfg, self.gen
        assert self.pop is not None and self.fitness is not None
        if self.n_isl > 1:
            self._breed_islands()
            return
        if self._rs_due:
            self._rs_due = False
            self._restart_population()
            return
        p, e = cfg.population_size, cfg.elitism
        order = np.argsort(-self.fitness, kind="stable")
        elite = self.pop[order[:e]].copy()
        n_children = p - e
        half = math.ceil(n_children / 2)
        parents = SELECTION[cfg.selection.method].fn(self.fitness, 2 * half, self.rng, cfg.selection)
        p1, p2 = self.pop[parents[:half]], self.pop[parents[half:]]
        c1, c2 = crossover_pairs(p1, p2, self.rng, cfg.crossover, self.gid)
        children = np.vstack([c1, c2])[:n_children]
        sched = self._schedule
        self._parent_fit = None
        self._sync_sigmas()
        if sched == "self_adaptive":
            # child sigma: parents' average after crossover (own parent's sigma without crossover), then log-normal mutation
            s1, s2 = self.sigmas[parents[:half]], self.sigmas[parents[half:]]
            if cfg.crossover.method == "none":
                cs = np.concatenate([s1, s2])[:n_children]
            else:
                cs = np.concatenate([(s1 + s2) / 2, (s1 + s2) / 2])[:n_children]
            cs = self_adapt_sigma(cs, self.rng, cfg.mutation, self.problem.n_genes)
            children = mutate(children, self.rng, cfg.mutation, g, cfg.max_generations, self.problem.init_scale,
                              sigma=cs[:, None])
            self.sigmas = np.concatenate([self.sigmas[order[:e]], cs])  # elites keep their sigma
        elif sched == "one_fifth":
            pf = np.maximum(self.fitness[parents[:half]], self.fitness[parents[half:]])
            self._parent_fit = np.concatenate([pf, pf])[:n_children]
            children = mutate(children, self.rng, cfg.mutation, g, cfg.max_generations, self.problem.init_scale,
                              sigma=self.sigma_global)
        else:
            children = mutate(children, self.rng, cfg.mutation, g, cfg.max_generations, self.problem.init_scale)
        self.pop = np.vstack([elite, children]) if e else children
        self.n_elite_now = e
        self._carry = None
        if e and cfg.carries_elites:
            idx = order[:e]
            self._carry = (self.fitness[idx].copy(), self.outcomes[idx].copy(),
                           None if self.on_pad is None else self.on_pad[idx].copy())

    # ---- island model ---------------------------------------------------------------------------
    def _migrate(self) -> bool:
        """Copy the `migrants` best of every island over the worst of its target island (simultaneously for all islands)."""
        cfg, n = self.cfg, self.n_isl
        mg, g = cfg.islands, self.gen
        if g % mg.migration_interval != 0 or mg.migrants < 1:
            return False
        if mg.topology == "random":  # a new random cycle: every island sends to exactly one island and receives from one
            perm = self.rng.permutation(n)
            target = np.empty(n, dtype=int)
            target[perm] = np.roll(perm, -1)
        else:
            target = (np.arange(n) + 1) % n
        m = mg.migrants
        adaptive = self.sigmas is not None and self._schedule == "self_adaptive"
        self.pop, self.fitness, self.outcomes = self.pop.copy(), self.fitness.copy(), self.outcomes.copy()
        if self.on_pad is not None:
            self.on_pad = self.on_pad.copy()
        if adaptive:
            self.sigmas = self.sigmas.copy()
        snap = []
        for k in range(n):
            lo, hi = self.isl_bounds[k], self.isl_bounds[k + 1]
            r = lo + np.argsort(-self.fitness[lo:hi], kind="stable")[:m]
            snap.append((self.pop[r].copy(), self.fitness[r].copy(), self.outcomes[r].copy(),
                         None if self.on_pad is None else self.on_pad[r].copy(),
                         self.sigmas[r].copy() if adaptive else None))
        for k in range(n):
            t = int(target[k])
            lo, hi = self.isl_bounds[t], self.isl_bounds[t + 1]
            worst = lo + np.argsort(self.fitness[lo:hi], kind="stable")[:m]
            gen_, fit_, oc_, pad_, sig_ = snap[k]
            self.pop[worst], self.fitness[worst], self.outcomes[worst] = gen_, fit_, oc_
            if pad_ is not None:
                self.on_pad[worst] = pad_
            if sig_ is not None:
                self.sigmas[worst] = sig_
        return True

    def _island_order(self, lo: int, hi: int) -> np.ndarray:
        """Indices (relative to the island) from best to worst; on-pad landers first when the success criterion needs it."""
        fit = self.fitness[lo:hi]
        if needs_pad(self.cfg) and self.on_pad is not None and self.outcomes is not None:
            good = (self.on_pad[lo:hi] & (self.outcomes[lo:hi] == LANDED)).astype(int)
            return np.lexsort((-fit, -good))
        return np.argsort(-fit, kind="stable")

    def _breed_islands(self) -> None:
        """Breed every island on its own (selection, crossover, mutation, elites, restart); migration happens first."""
        cfg, g = self.cfg, self.gen
        assert self.pop is not None and self.fitness is not None
        m, e, sched = cfg.mutation, cfg.elitism, self._schedule
        self._sync_sigmas()
        self._mig_flag = self._migrate()
        blocks, sig_blocks, elites = [], [], []
        carry_rows, carry_fit, carry_oc, carry_pad = [], [], [], []
        best_head = (-math.inf, -1)  # best elite of the previous generation (shown as "best", its genome in the network view)
        for k in range(self.n_isl):
            lo, hi = int(self.isl_bounds[k]), int(self.isl_bounds[k + 1])
            size = hi - lo
            fit = self.fitness[lo:hi]
            pop = self.pop[lo:hi]
            sig = self.sigmas[lo:hi] if sched == "self_adaptive" else None
            order = np.argsort(-fit, kind="stable")
            if self._isl_rs_due[k]:  # restart this island only
                self._isl_rs_due[k] = False
                keep = min(max(cfg.restart.keep, e), size - 1)
                idx = self._island_order(lo, hi)[:keep]
                fresh = self.problem.init_population(size - keep, self.rng)
                block = np.vstack([pop[idx].copy(), fresh])
                if sched == "self_adaptive":
                    sig_blocks.append(np.concatenate([sig[idx], np.full(size - keep, m.sigma)]))
                self.isl_sigma[k] = m.sigma
                self._isl_parent_fit[k] = None
                self._isl_win[k] = [0, 0, 0]
                self._rs_flag = True
                self._isl_rs_last[k] = g
                self._isl_rs_best[k], self._isl_rs_improve[k] = -math.inf, g
                n_el, el_idx, head = keep, idx[:e], idx[0]
            else:
                n_children = size - e
                half = math.ceil(n_children / 2)
                parents = SELECTION[cfg.selection.method].fn(fit, 2 * half, self.rng, cfg.selection)
                p1, p2 = pop[parents[:half]], pop[parents[half:]]
                c1, c2 = crossover_pairs(p1, p2, self.rng, cfg.crossover, self.gid)
                children = np.vstack([c1, c2])[:n_children]
                self._isl_parent_fit[k] = None
                if sched == "self_adaptive":
                    s1, s2 = sig[parents[:half]], sig[parents[half:]]
                    if cfg.crossover.method == "none":
                        cs = np.concatenate([s1, s2])[:n_children]
                    else:
                        cs = np.concatenate([(s1 + s2) / 2, (s1 + s2) / 2])[:n_children]
                    cs = self_adapt_sigma(cs, self.rng, m, self.problem.n_genes)
                    children = mutate(children, self.rng, m, g, cfg.max_generations, self.problem.init_scale, sigma=cs[:, None])
                    sig_blocks.append(np.concatenate([sig[order[:e]], cs]))
                elif sched == "one_fifth":
                    pf = np.maximum(fit[parents[:half]], fit[parents[half:]])
                    self._isl_parent_fit[k] = np.concatenate([pf, pf])[:n_children]
                    children = mutate(children, self.rng, m, g, cfg.max_generations, self.problem.init_scale,
                                      sigma=self.isl_sigma[k])
                else:
                    children = mutate(children, self.rng, m, g, cfg.max_generations, self.problem.init_scale)
                block = np.vstack([pop[order[:e]].copy(), children]) if e else children
                n_el, el_idx, head = e, order[:e], order[0]
            blocks.append(block)
            elites.append(n_el)
            if n_el and self.fitness[lo + head] > best_head[0]:
                best_head = (float(self.fitness[lo + head]), sum(len(b) for b in blocks[:-1]))
            if e and cfg.carries_elites:
                carry_rows.append(sum(len(b) for b in blocks[:-1]) + np.arange(len(el_idx)))
                carry_fit.append(self.fitness[lo + el_idx])
                carry_oc.append(self.outcomes[lo + el_idx])
                if self.on_pad is not None:
                    carry_pad.append(self.on_pad[lo + el_idx])
        self.pop = np.vstack(blocks)
        if sched == "self_adaptive":
            self.sigmas = np.concatenate(sig_blocks)
        self.isl_elite = elites
        self.n_elite_now = sum(elites)
        self._carry = self._carry_rows = None
        if carry_rows:
            self._carry_rows = np.concatenate(carry_rows)
            self._carry = (np.concatenate(carry_fit), np.concatenate(carry_oc),
                           np.concatenate(carry_pad) if carry_pad else None)
        self._best_head = best_head[1]

    def _track_restart_islands(self, g: int, fit: np.ndarray) -> None:
        """Per-island stagnation: judged on the island's own best fitness (running maximum since its last restart)."""
        cfg, r = self.cfg, self.cfg.restart
        if not r.enabled:
            return
        for k in range(self.n_isl):
            crit = float(fit[self.isl_bounds[k]:self.isl_bounds[k + 1]].max())
            if crit > self._isl_rs_best[k]:
                self._isl_rs_best[k], self._isl_rs_improve[k] = crit, g
            if (g - self._isl_rs_improve[k] >= r.patience and g - self._isl_rs_last[k] >= cfg.restart_gap
                    and g + 1 < cfg.max_generations):
                self._isl_rs_due[k] = True

    def _adapt_one_fifth_islands(self, fit: np.ndarray) -> None:
        m = self.cfg.mutation
        if self._schedule != "one_fifth":
            return
        for k in range(self.n_isl):
            pf = self._isl_parent_fit[k]
            if pf is None:
                continue
            fk = fit[self.isl_bounds[k]:self.isl_bounds[k + 1]]
            w = self._isl_win[k]
            w[0] += int((fk[len(fk) - len(pf):] > pf).sum())
            w[1] += len(pf)
            w[2] += 1
            if w[2] >= m.adapt_every:
                self.isl_sigma[k] = one_fifth_update(self.isl_sigma[k], w[0] / max(1, w[1]), m)
                self._isl_win[k] = [0, 0, 0]

    def _set_shown(self, rows: np.ndarray) -> None:
        """Island model: describe the individuals the scene draws (`rows` of `pop`)."""
        role = np.zeros(len(rows), dtype=np.int64)
        best = None
        if self.gen > 0:
            head = np.zeros(len(self.pop), dtype=bool)
            for k in range(self.n_isl):
                head[self.isl_bounds[k]:self.isl_bounds[k] + self.isl_elite[k]] = True
            role[head[rows]] = 1
            b = self._best_head
            if b >= 0 and self.isl_elite[int(self.row_island[b])]:
                best = self.pop[b].copy()
                hit = np.flatnonzero(rows == b)
                if hit.size:
                    role[hit[0]] = 2
        self.shown = (self.row_island[rows].copy(), role, best)

    def _restart_population(self) -> None:
        """Keep the `keep` best individuals (at least the elites), re-initialise the rest and reset the adaptive sigma."""
        cfg, g = self.cfg, self.gen
        assert self.pop is not None and self.fitness is not None
        p, m = cfg.population_size, cfg.mutation
        keep = min(max(cfg.restart.keep, cfg.elitism), p - 1)
        # same ordering idea as the champion: with the on-pad requirement, on-pad landers first, then fitness
        if needs_pad(cfg) and self.on_pad is not None and self.outcomes is not None:
            good = (self.on_pad & (self.outcomes == LANDED)).astype(int)
            order = np.lexsort((-self.fitness, -good))
        else:
            order = np.argsort(-self.fitness, kind="stable")
        idx = order[:keep]
        fresh = self.problem.init_population(p - keep, self.rng)
        self.pop = np.vstack([self.pop[idx].copy(), fresh])
        self.n_elite_now = keep
        if self._schedule == "self_adaptive":
            self.sigmas = np.concatenate([self.sigmas[idx], np.full(p - keep, m.sigma)]) if self.sigmas is not None                 else np.full(p, m.sigma)
        elif self._schedule == "one_fifth":
            self.sigma_global = m.sigma
        self._parent_fit = None
        self._succ = self._trials = self._win_gens = 0
        self._carry = None
        e = cfg.elitism
        if e and cfg.carries_elites:  # kept individuals are sorted best first, so the first `e` are the elites
            self._carry = (self.fitness[idx[:e]].copy(), self.outcomes[idx[:e]].copy(),
                           None if self.on_pad is None else self.on_pad[idx[:e]].copy())
        self._rs_flag = True
        self._rs_last = g
        self._rs_best, self._rs_improve_gen = -math.inf, g

    def _track_restart(self, g: int, best: float, val: float) -> None:
        """Update the stagnation counter and decide whether the next generation starts from a partial restart."""
        cfg = self.cfg
        r = cfg.restart
        if not r.enabled or cfg.algorithm != "ga":
            return
        if cfg.evaluation.val_every >= r.patience:  # validation too sparse to judge stagnation: use the best fitness
            crit = best
        else:
            crit = val
        if not math.isnan(crit) and crit > self._rs_best:
            self._rs_best, self._rs_improve_gen = crit, g
        if (g - self._rs_improve_gen >= r.patience and g - self._rs_last >= cfg.restart_gap
                and g + 1 < cfg.max_generations):
            self._rs_due = True

    # ---- one generation ---------------------------------------------------------------------
    def training_seeds(self, gen: int) -> list[int]:
        ev = self.cfg.evaluation
        g = 0 if ev.seed_policy == "fixed" else gen
        return [episode_seed(self.cfg.seed, g, k) for k in range(ev.episodes_per_eval)]

    def run_generation(self, on_step: Callable[[Snapshot], None] | None = None,
                       should_stop: Callable[[], bool] | None = None) -> GenerationStats | None:
        """Evaluate the next generation. Returns None if interrupted (nothing is recorded, the same generation can be re-run)."""
        if self.done:
            raise RuntimeError("run is already finished")
        self._apply_pending(self.gen)
        t0, pause0 = time.perf_counter(), self.paused_time
        if not self._pop_ready:
            self._prepare_population()
        assert self.pop is not None
        cfg, g = self.cfg, self.gen
        carry = self._carry if g > 0 else None
        e = len(carry[0]) if carry is not None else 0
        if self.n_isl > 1:
            # all islands are simulated together on the same terrains (common random numbers)
            sim = np.arange(len(self.pop))
            if carry is not None and self._carry_rows is not None:  # elites of every island are carried: simulate the rest
                keep = np.ones(len(self.pop), dtype=bool)
                keep[self._carry_rows] = False
                sim = np.flatnonzero(keep)
            self._set_shown(sim)
            if self.on_population_ready is not None:
                self.on_population_ready(g, self.n_elite_now if carry is None else 0, self.pop[sim])
            res = self.problem.evaluate(self.pop[sim], self.training_seeds(g), on_step, should_stop)
            if getattr(res, "aborted", False):
                return None
            if carry is not None and self._carry_rows is not None:
                n = len(self.pop)
                fit_, oc_ = np.empty(n), np.empty(n, dtype=res.outcomes.dtype)
                fit_[sim], oc_[sim] = res.fitness, res.outcomes
                fit_[self._carry_rows], oc_[self._carry_rows] = carry[0], carry[1]
                if res.on_pad is not None:
                    pad_ = np.zeros(n, dtype=bool)
                    pad_[sim] = res.on_pad
                    if carry[2] is not None:
                        pad_[self._carry_rows] = carry[2]
                    res.on_pad = pad_
                res.fitness, res.outcomes = fit_, oc_
        else:
            if self.on_population_ready is not None:
                if carry is None:
                    self.on_population_ready(g, self.n_elite_now, self.pop)
                else:  # carried elites are not simulated, so only the children are shown
                    self.on_population_ready(g, 0, self.pop[e:])
            res = self.problem.evaluate(self.pop[e:], self.training_seeds(g), on_step, should_stop)
            if getattr(res, "aborted", False):
                return None
            if carry is not None:
                res.fitness = np.concatenate([carry[0], res.fitness])
                res.outcomes = np.concatenate([carry[1], res.outcomes])
                if res.on_pad is not None and carry[2] is not None:
                    res.on_pad = np.concatenate([carry[2], res.on_pad])
        fit = res.fitness
        self.fitness = fit
        self.outcomes, self.on_pad = res.outcomes, res.on_pad
        best_idx = int(np.argmax(fit))
        best = float(fit[best_idx])
        if best > self.best_ever:
            self.best_ever = best
            self.last_improve_gen = g
        self.history.hall_of_fame.append(self.pop[best_idx].copy())
        self.evals_total += res.episodes
        self.env_steps_total += res.env_steps

        val = math.nan
        if g % cfg.evaluation.val_every == 0 or g + 1 >= cfg.max_generations:
            val = self._validate(self.pop[best_idx], g)

        sig_lo = sig_hi = math.nan
        if cfg.algorithm == "hill_climbing":
            self.parent = baselines.hill_climbing_update(self.pop, fit)
            div_std = div_dist = math.nan
            sigma = sigma_at(cfg.mutation, g, cfg.max_generations)
        else:
            drng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 7777, g]))
            div_std = mean_gene_std(self.pop)
            div_dist = mean_pairwise_distance(self.pop, drng)
            sigma = sigma_at(cfg.mutation, g, cfg.max_generations) if cfg.algorithm == "ga" else math.nan
            if self._schedule == "self_adaptive" and self.sigmas is not None:
                sigma, sig_lo, sig_hi = float(self.sigmas.mean()), float(self.sigmas.min()), float(self.sigmas.max())
            elif self._schedule == "one_fifth" and self.n_isl > 1 and None not in self.isl_sigma:
                sigma = float(np.mean(self.isl_sigma))
            elif self._schedule == "one_fifth" and self.sigma_global is not None:
                sigma = self.sigma_global
        oc = res.outcomes
        self.active_time += time.perf_counter() - t0 - (self.paused_time - pause0)
        stats = GenerationStats(
            gen=g, best=best, mean=float(fit.mean()), median=float(np.median(fit)), worst=float(fit.min()),
            std=float(fit.std()), best_ever=self.best_ever, val_score=val, val_on_pad=self.last_val_pad if not math.isnan(val) else math.nan,
            champ_val_on_pad=self.best_val_pad,
            diversity_std=div_std,
            diversity_dist=div_dist, evals_total=self.evals_total, env_steps_total=self.env_steps_total,
            landed=int((oc == LANDED).sum()), crashed=int((oc == CRASHED).sum()),
            out_of_bounds=int((oc == OUT_OF_BOUNDS).sum()), timeout=int((oc == TIMEOUT).sum()),
            sigma=sigma, sigma_lo=sig_lo, sigma_hi=sig_hi, wall_time_s=self.active_time,
            on_pad=0 if res.on_pad is None else int((res.on_pad & (oc == LANDED)).sum()),
            restart=int(self._rs_flag), migration=int(self._mig_flag),
        )
        if self.n_isl > 1:
            sl = [fit[self.isl_bounds[k]:self.isl_bounds[k + 1]] for k in range(self.n_isl)]
            stats.isl_best = ";".join(repr(float(x.max())) for x in sl)
            stats.isl_mean = ";".join(repr(float(x.mean())) for x in sl)
        self._rs_flag = self._mig_flag = False
        self.history.stats.append(stats)
        if self.n_isl > 1:
            self._track_restart_islands(g, fit)
            self._adapt_one_fifth_islands(fit)
        else:
            self._track_restart(g, best, val)
            self._adapt_one_fifth(fit)
        self.gen += 1
        self._pop_ready = False

        self._apply_pending(self.gen)  # tweaks made during this generation can also affect termination
        cfg = self.cfg
        if self.gen >= cfg.max_generations:
            self.done, self.stop_reason = True, "max_generations"
        elif cfg.target_fitness is not None and not math.isnan(val) and val >= cfg.target_fitness:
            self.done, self.stop_reason = True, "target_fitness"
        elif cfg.stagnation_generations is not None and g - self.last_improve_gen >= cfg.stagnation_generations:
            self.done, self.stop_reason = True, "stagnation"
        return stats

    def _adapt_one_fifth(self, fit: np.ndarray) -> None:
        """Rechenberg 1/5 rule: success = child fitter than its better parent; every `adapt_every` generations adjust sigma."""
        m = self.cfg.mutation
        if self._schedule != "one_fifth" or self._parent_fit is None:
            return
        child_fit = fit[len(fit) - len(self._parent_fit):]
        self._succ += int((child_fit > self._parent_fit).sum())
        self._trials += len(child_fit)
        self._win_gens += 1
        if self._win_gens >= m.adapt_every:
            assert self.sigma_global is not None
            self.sigma_global = one_fifth_update(self.sigma_global, self._succ / max(1, self._trials), m)
            self._succ = self._trials = self._win_gens = 0

    def _validate(self, genome: np.ndarray, g: int) -> float:
        n = self.cfg.evaluation.val_episodes
        sp = getattr(self.problem, "score_and_pad", None)
        if sp is not None:
            score, rate = sp(genome, val_seeds(n))
        else:
            score, rate = self.problem.score_genome(genome, val_seeds(n)), None
        self.last_val_pad = math.nan if rate is None else rate
        self.last_val_gen = g
        if champion_better(self.cfg, score, self.last_val_pad, self.best_val, self.best_val_pad):
            self.best_val, self.best_val_genome = score, genome.copy()
            self.best_val_pad = self.last_val_pad
            self.history.best_val_on_pad = None if math.isnan(self.best_val_pad) else self.best_val_pad
            self.history.best_val_score = score
            self.history.best_val_generation = g
        return score

    # ---- end of run ---------------------------------------------------------------------------
    def finalize(self, progress: Callable[[int, int], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> RunHistory:
        """Final score of the best-validated individual on `final_episodes` fresh seeds."""
        h = self.history
        if not self.history.hall_of_fame:
            h.status = "stopped"
            h.total_time_s = self.active_time
            return h
        if self.last_val_gen != self.gen - 1:  # last generation's best has not been validated yet
            self._validate(h.hall_of_fame[-1], self.gen - 1)
        assert self.best_val_genome is not None
        seeds = final_seeds(self.cfg.evaluation.final_episodes)
        full = getattr(self.problem, "genome_episodes_full", None)
        if full is not None:
            r, oc, pad = full(self.best_val_genome, seeds, progress, should_stop)
            score = float(r.mean()) if len(r) else float("nan")
            if len(r) and self.cfg.problem.name == "lunar_lander" and not (should_stop is not None and should_stop()):
                h.final_landed_rate = float((oc == LANDED).mean())
                h.final_on_pad_rate = float((pad & (oc == LANDED)).mean())
        else:
            score = self.problem.score_genome(self.best_val_genome, seeds, progress, should_stop)
        cancelled = should_stop is not None and should_stop()
        natural = self.stop_reason is not None
        h.status = "finished" if natural else "stopped"
        if not cancelled:
            h.final_score = float(score)
            h.solved = is_solved(self.cfg, float(score), h.final_on_pad_rate, self.problem.solved_threshold)
        h.total_time_s = self.active_time
        return h
