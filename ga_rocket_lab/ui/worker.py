"""Background threads that run simulations. They talk to the UI only through Qt signals (SPEC 14)."""

from __future__ import annotations

import logging
import threading
import time
import traceback

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..config import Config
from ..sim.snapshot import Snapshot

log = logging.getLogger(__name__)

BASE_STEPS_PER_SEC = 50.0
FRAME_INTERVAL = 1.0 / 60.0
TURBO = 0.0


class _Sink:
    """on_step callable with a `want()` hook so snapshots are only built when they will be drawn."""

    def __init__(self, worker: "SimWorker"):
        self.worker = worker

    def want(self) -> bool:
        w = self.worker
        return w.speed != TURBO and (time.perf_counter() - w._last_emit) >= FRAME_INTERVAL

    def parallel_ok(self) -> bool:
        """Turbo draws nothing, so the generation may be simulated on several processes."""
        return self.worker.speed == TURBO

    def __call__(self, snap: Snapshot) -> None:
        w = self.worker
        w._last_emit = time.perf_counter()
        w.frame.emit(snap)


class SimWorker(QThread):
    frame = Signal(object)
    state_changed = Signal(str)
    error = Signal(str)
    speed_report = Signal(float)

    def __init__(self, speed: float = 1.0):
        super().__init__()
        self.speed = speed  # 1, 4, 16 or TURBO (0)
        self._run_ok = threading.Event()
        self._run_ok.set()
        self._stop_flag = False
        self._last_emit = 0.0
        self._deadline = 0.0
        self._win_t = time.perf_counter()
        self._win_steps = 0
        self._sink = _Sink(self)
        self.paused_total = 0.0

    # ---- commands (thread-safe flags) -----------------------------------------------------------
    def set_speed(self, speed: float) -> None:
        self.speed = speed
        self._deadline = 0.0

    def pause(self) -> None:
        self._run_ok.clear()

    def resume(self) -> None:
        self._run_ok.set()

    @property
    def is_paused(self) -> bool:
        return not self._run_ok.is_set()

    def stop(self) -> None:
        self._stop_flag = True
        self._run_ok.set()

    # ---- called from the worker thread ----------------------------------------------------------
    def checkpoint(self) -> bool:
        """Called after every simulation step: honours pause, paces to the chosen speed. True = stop requested."""
        if self._stop_flag:
            return True
        if not self._run_ok.is_set():
            self._wait_if_paused()
            if self._stop_flag:
                return True
        sp = self.speed
        now = time.perf_counter()
        if sp != TURBO:
            step_time = 1.0 / (BASE_STEPS_PER_SEC * sp)
            if self._deadline == 0.0 or now - self._deadline > 0.25:
                self._deadline = now
            self._deadline += step_time
            delay = self._deadline - now
            if delay > 0:
                time.sleep(delay)
        self._win_steps += 1
        if now - self._win_t >= 0.5:
            self.speed_report.emit(self._win_steps / ((now - self._win_t) * BASE_STEPS_PER_SEC))
            self._win_t, self._win_steps = now, 0
        return False

    def _wait_if_paused(self) -> None:
        t0 = time.perf_counter()
        self.state_changed.emit("paused")
        while not self._run_ok.wait(0.05):
            if self._stop_flag:
                break
        dt = time.perf_counter() - t0
        self.paused_total += dt
        self._deadline = 0.0
        self._win_t, self._win_steps = time.perf_counter(), 0
        self.on_resumed(dt)
        self.state_changed.emit("running")

    def on_resumed(self, paused_seconds: float) -> None:
        pass


class TrainWorker(SimWorker):
    generation_started = Signal(int, int, object)  # gen, n_elite (leading rows), best genome or None
    islands_started = Signal(object, object)  # island model: island of every drawn individual, role of each (0/1/2)
    generation_done = Signal(object)  # GenerationStats
    change_applied = Signal(object)  # ConfigChange
    progress = Signal(int, int)  # final evaluation progress
    run_finished = Signal(object, object)  # RunHistory, folder (str | None)
    session_ready = Signal(object)

    def __init__(self, cfg: Config, speed: float = 1.0, start_paused: bool = False):
        super().__init__(speed)
        self.cfg = cfg
        self.session = None
        self._cancel_final = False
        self._one_gen = False
        self._pending: Config | None = None
        self._pending_lock = threading.Lock()
        if start_paused:
            self.pause()

    # ---- extra commands ---------------------------------------------------------------------------
    def set_pending(self, cfg: Config | None) -> None:
        with self._pending_lock:
            self._pending = cfg

    def next_generation(self) -> None:
        self._one_gen = True
        self.resume()

    def cancel_final(self) -> None:
        self._cancel_final = True

    def on_resumed(self, paused_seconds: float) -> None:
        if self.session is not None:
            self.session.engine.paused_time += paused_seconds

    def _push_pending(self) -> None:
        with self._pending_lock:
            cfg, self._pending = self._pending, None
        if cfg is not None and self.session is not None:
            try:
                self.session.engine.set_pending(cfg)
            except ValueError as e:
                self.error.emit(f"Could not apply the changes: {e}")

    def _population_ready(self, gen: int, n_elite: int, pop: np.ndarray) -> None:
        best = pop[0].copy() if n_elite > 0 and (gen > 0 or self.cfg.algorithm == "hill_climbing") else None
        eng = self.session.engine if self.session is not None else None
        if eng is not None and eng.n_isl > 1 and eng.shown is not None:
            ids, roles, best = eng.shown
            self.islands_started.emit(ids, roles)
        self.generation_started.emit(gen, n_elite, best)

    def run(self) -> None:  # noqa: D401
        from ..session import RunSession

        session = None
        try:
            session = RunSession(self.cfg)
            self.session = session
            session.engine.on_population_ready = self._population_ready
            self.session_ready.emit(session)
            self.state_changed.emit("running")
            n_changes = 0
            while not session.done and not self._stop_flag:
                if not self._run_ok.is_set():
                    self._wait_if_paused()
                    if self._stop_flag:
                        break
                self._push_pending()
                stats = session.run_generation(self._sink, self.checkpoint)
                if stats is None:
                    break
                while n_changes < len(session.history.changes):
                    self.change_applied.emit(session.history.changes[n_changes])
                    n_changes += 1
                self.generation_done.emit(stats)
                if self._one_gen:
                    self._one_gen = False
                    self.pause()
            self.state_changed.emit("finishing")
            hist = session.finish(progress=lambda i, n: self.progress.emit(i, n), should_stop=lambda: self._cancel_final)
            self.run_finished.emit(hist, str(session.folder) if session.folder else None)
        except Exception as exc:  # the app must survive any worker failure
            log.error("worker failed: %s", traceback.format_exc())
            self.error.emit(f"{type(exc).__name__}: {exc}")
            hist = None
            if session is not None:
                try:
                    hist = session.finish(error=True)
                except Exception:
                    log.error("could not save failed run: %s", traceback.format_exc())
            self.run_finished.emit(hist, str(session.folder) if session is not None and session.folder else None)
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    log.error("could not close the session: %s", traceback.format_exc())


class ReplayWorker(SimWorker):
    """Replays one genome on one seed inside the same SimView."""

    finished_score = Signal(float, int)  # total reward, outcome code
    outcome = Signal(int)

    def __init__(self, cfg: Config, genome: np.ndarray, seed: int, speed: float = 1.0):
        super().__init__(speed if speed != TURBO else 16.0)
        self.cfg, self.genome, self.seed = cfg, genome, seed

    def set_speed(self, speed: float) -> None:
        super().set_speed(speed if speed != TURBO else 16.0)

    def run(self) -> None:
        from ..problems.lunar_lander import LunarLander

        prob = None
        try:
            prob = LunarLander(self.cfg)
            self.state_changed.emit("running")
            res = prob.evaluate(self.genome[None, :], [self.seed], self._sink, self.checkpoint)
            if not res.aborted:
                self.finished_score.emit(float(res.fitness[0]), int(res.outcomes[0]))
        except Exception as exc:
            log.error("replay failed: %s", traceback.format_exc())
            self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if prob is not None:
                prob.close()


class ChampionWorker(SimWorker):
    """Champion mode: each champion flies in its own environment, all on the same seed (SPEC 8)."""

    episode_started = Signal(int, bool)  # episode counter, weather was (re)applied
    episode_result = Signal(object)  # list of (landed, score, on_pad), one per champion
    episode_ended = Signal()

    HOLD_SECONDS = 1.0

    def __init__(self, champions: list, weather: dict, new_terrain: bool, crowd: int, speed: float = 1.0,
                 counter_start: int = 0):
        super().__init__(speed if speed != TURBO else 16.0)
        self.champions = champions  # list of ga_rocket_lab.champion.Champion
        self.new_terrain = new_terrain
        self.crowd = crowd
        self._weather = dict(weather)
        self._weather_dirty = True
        self._applied_weather: dict | None = None
        self._apply_now = False
        self._lock = threading.Lock()
        self.counter = counter_start
        self._fixed_seed_counter = counter_start

    def set_speed(self, speed: float) -> None:
        super().set_speed(speed if speed != TURBO else 16.0)

    def set_weather(self, weather: dict) -> None:
        with self._lock:
            self._weather = dict(weather)

    def apply_now(self) -> None:
        self._apply_now = True

    def _hold(self, seconds: float) -> None:
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end and not self._stop_flag and not self._apply_now:
            if self.checkpoint_idle():
                return
            time.sleep(0.02)

    def checkpoint_idle(self) -> bool:
        if self._stop_flag:
            return True
        if not self._run_ok.is_set():
            self._wait_if_paused()
        return self._stop_flag

    def run(self) -> None:
        from ..config import Config
        from ..evaluate import champion_config
        from ..nn.mlp import MLP
        from ..problems.lunar_lander import LunarLander, lander_snapshot
        from ..sim.population_runner import Group, Lockstep

        prob = None
        try:
            first = self.champions[0]
            prob = LunarLander(champion_config(first))
            mlps = [MLP([8, *c.hidden, 4], c.activation) for c in self.champions]
            groups = [Group(m, c.genome[None, :]) for m, c in zip(mlps, self.champions)]
            if self.crowd > 0:
                rng = np.random.Generator(np.random.PCG64(0))
                groups.append(Group(mlps[0], mlps[0].init_population(self.crowd, rng, 0.5)))
            n = sum(g.genomes.shape[0] for g in groups)
            self.state_changed.emit("running")
            while not self._stop_flag:
                with self._lock:
                    weather = dict(self._weather)
                changed = weather != self._applied_weather
                prob.set_weather(**weather)
                self._applied_weather = weather
                envs = prob.envs(n)
                for e in envs:
                    prob.prepare_env(e)
                run = Lockstep(envs, groups, prob.classify, prob.pad_fn)
                seed = 2_000_000 + (self.counter if self.new_terrain else self._fixed_seed_counter)
                run.reset([seed] * n)
                self._apply_now = False
                self.episode_started.emit(self.counter, changed)
                self._sink(lander_snapshot(run, True, 0))
                aborted = False
                while run.step():
                    if self._sink.want():
                        self._sink(lander_snapshot(run, False, 0))
                    if self.checkpoint() or self._apply_now:
                        aborted = True
                        break
                if self._stop_flag:
                    break
                self._sink(lander_snapshot(run, False, 0))
                if not aborted:
                    from ..sim.snapshot import LANDED

                    k = len(self.champions)
                    self.episode_result.emit([(bool(run.outcome[i] == LANDED), float(run.total[i]), bool(run.on_pad[i])) for i in range(k)])
                    self._hold(self.HOLD_SECONDS)
                    if self.new_terrain:
                        self.counter += 1
                else:
                    self.counter += 1 if self.new_terrain else 0
                self.episode_ended.emit()
        except Exception as exc:
            log.error("champion worker failed: %s", traceback.format_exc())
            self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if prob is not None:
                prob.close()
