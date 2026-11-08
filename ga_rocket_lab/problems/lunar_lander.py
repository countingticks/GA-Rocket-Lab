"""Gymnasium LunarLander-v3 with snapshots for drawing (SPEC 5).

All Gymnasium-internals knowledge lives here (verified in scripts/spike_lander.py).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d import lunar_lander as ll

from ..config import Config
from ..sim.population_runner import Lockstep
from ..sim.snapshot import CRASHED, FLYING, LANDED, OUT_OF_BOUNDS, TIMEOUT, Snapshot, Terrain
from .gym_control import GymControlProblem

SCALE = ll.SCALE
LANDER_POLY = np.array(ll.LANDER_POLY, dtype=np.float64) / SCALE
LEG_W, LEG_H = ll.LEG_W / SCALE, ll.LEG_H / SCALE
LEG_DOWN, LEG_AWAY = ll.LEG_DOWN / SCALE, ll.LEG_AWAY / SCALE
OBS_LABELS = ["x", "y", "vx", "vy", "angle", "ang. vel", "leg L", "leg R"]
ACTION_LABELS = ["noop", "left", "main", "right"]

WEATHER_KEYS = ("gravity", "enable_wind", "wind_power", "turbulence_power")


def classify_lander(env, obs: np.ndarray, term: bool, trunc: bool) -> int:
    u = env.unwrapped
    if term:
        if not u.lander.awake:
            return LANDED
        if abs(float(obs[0])) >= 1.0:
            return OUT_OF_BOUNDS
        return CRASHED
    return TIMEOUT if trunc else FLYING


def on_pad(env) -> bool:
    """True when both legs of the lander rest between the helipad's x limits (call after it has landed)."""
    u = env.unwrapped
    x1, x2 = float(u.helipad_x1), float(u.helipad_x2)
    return all(x1 <= float(leg.position.x) <= x2 for leg in u.legs)


def pad_distance(env) -> float:
    """Horizontal distance (world units) of the lander from the pad centre."""
    u = env.unwrapped
    return abs(float(u.lander.position.x) - 0.5 * (float(u.helipad_x1) + float(u.helipad_x2)))


def pad_fitness(total, outcome, pad, dist, *, w_env: float = 1.0, bonus: float = 50.0, penalty: float = 50.0,
                w_dist: float = 0.0) -> np.ndarray:
    """w_env * env_return + bonus * [landed on pad] - penalty * [landed off pad] - w_dist * |x_end - pad_centre|."""
    landed = np.asarray(outcome) == LANDED
    pad = np.asarray(pad, dtype=bool)
    adj = np.where(landed & pad, bonus, np.where(landed, -penalty, 0.0))
    return w_env * np.asarray(total, dtype=float) + adj - w_dist * np.asarray(dist, dtype=float)


def terrain_of(env) -> Terrain:
    u = env.unwrapped
    pts = [tuple(float(c) for c in poly[0]) for poly in u.sky_polys]
    pts.append(tuple(float(c) for c in u.sky_polys[-1][1]))
    return Terrain(np.array(pts), float(u.helipad_x1), float(u.helipad_x2), float(u.helipad_y))


class LunarLander(GymControlProblem):
    name = "lunar_lander"
    env_id = "LunarLander-v3"
    obs_dim = 8
    n_actions = 4
    solved_threshold = 200.0

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        p = cfg.problem
        self.weather = {"gravity": p.gravity, "enable_wind": p.enable_wind, "wind_power": p.wind_power,
                        "turbulence_power": p.turbulence_power}

    def pad_fn(self, env) -> bool:  # type: ignore[override]
        return on_pad(env)

    def dist_fn(self, env) -> float:  # type: ignore[override]
        return pad_distance(env)

    def shaped(self, total, outcome, on_pad_flags, dist) -> np.ndarray:
        p = self.cfg.problem
        if not p.pad_fitness:
            return total
        return pad_fitness(total, outcome, on_pad_flags, dist, w_env=p.pad_w_env, bonus=p.pad_bonus,
                           penalty=p.pad_penalty, w_dist=p.pad_w_dist)

    def set_weather(self, **kw) -> None:
        """Weather applies from the next reset() (SPEC 5.1)."""
        self.weather.update({k: v for k, v in kw.items() if k in WEATHER_KEYS})

    def make_env(self):
        w = self.weather
        return gym.make(self.env_id, continuous=False, gravity=w["gravity"], enable_wind=w["enable_wind"],
                        wind_power=w["wind_power"], turbulence_power=w["turbulence_power"])

    def classify(self, env, obs, term, trunc) -> int:
        return classify_lander(env, obs, term, trunc)

    def prepare_env(self, env) -> None:
        u = env.unwrapped
        for k, v in self.weather.items():
            setattr(u, k, v)

    def make_snapshot(self, run: Lockstep, first: bool, episode: int) -> Snapshot:
        return lander_snapshot(run, first, episode)


def lander_snapshot(run: Lockstep, first: bool, episode: int) -> Snapshot:
    n = run.n
    pos = np.zeros((n, 3))
    legs = np.zeros((n, 2, 4))
    for i, env in enumerate(run.envs):
        u = env.unwrapped
        p = u.lander.position
        pos[i] = (p.x, p.y, u.lander.angle)
        for j, leg in enumerate(u.legs):
            lp = leg.position
            legs[i, j] = (lp.x, lp.y, leg.angle, 1.0 if leg.ground_contact else 0.0)
    return Snapshot(
        step=run.step_count, episode=episode, pos=pos, legs=legs, action=run.action.copy(),
        state=run.outcome.copy(), step_of_end=run.end_step.copy(), obs=run.obs.copy(),
        terrain=terrain_of(run.envs[0]) if first else None, total_reward=run.total.copy(),
    )
