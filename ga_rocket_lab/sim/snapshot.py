"""Snapshots handed to the UI for drawing. They contain only NumPy arrays / plain values, never Box2D objects."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Outcome codes (also used in EvalResult.outcomes)
FLYING = -1
LANDED = 0
CRASHED = 1
OUT_OF_BOUNDS = 2
TIMEOUT = 3
OUTCOME_NAMES = {FLYING: "flying", LANDED: "landed", CRASHED: "crashed", OUT_OF_BOUNDS: "out_of_bounds", TIMEOUT: "timeout"}

WORLD_W = 20.0
WORLD_H = 400.0 / 30.0


@dataclass
class Terrain:
    points: np.ndarray  # (11, 2) polyline of the ground
    helipad_x1: float
    helipad_x2: float
    helipad_y: float


@dataclass
class Snapshot:
    """State of all lander environments at one simulation step."""

    step: int
    episode: int  # index k of the episode within the evaluation (0 for the first)
    pos: np.ndarray  # (P, 3): x, y, angle of each lander
    legs: np.ndarray  # (P, 2, 4): x, y, angle, contact per leg
    action: np.ndarray  # (P,) int
    state: np.ndarray  # (P,) int outcome codes (FLYING while active)
    step_of_end: np.ndarray  # (P,) step at which each individual ended (-1 while flying)
    obs: np.ndarray  # (P, 8) observations used for the last decision
    terrain: Terrain | None = None  # present on the first snapshot of an episode (and cached by the UI)
    total_reward: np.ndarray = field(default_factory=lambda: np.zeros(0))
