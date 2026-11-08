"""CartPole-v1 (headless benchmark for tests and the CLI)."""

from __future__ import annotations

import numpy as np

from ..sim.snapshot import CRASHED, TIMEOUT
from .gym_control import GymControlProblem


class CartPole(GymControlProblem):
    name = "cartpole"
    env_id = "CartPole-v1"
    obs_dim = 4
    n_actions = 2
    solved_threshold = 475.0

    def classify(self, env, obs: np.ndarray, term: bool, trunc: bool) -> int:
        return TIMEOUT if trunc and not term else CRASHED
