"""Build the Problem described by a Config (imports Gymnasium lazily so headless GA tests stay light)."""

from __future__ import annotations

from ..config import Config
from .base import Problem


def build_problem(cfg: Config) -> Problem:
    name = cfg.problem.name
    if name == "rastrigin":
        from .rastrigin import Rastrigin

        return Rastrigin(cfg.problem.dim)
    if name == "cartpole":
        from .cartpole import CartPole

        return CartPole(cfg)
    if name == "lunar_lander":
        from .lunar_lander import LunarLander

        return LunarLander(cfg)
    raise ValueError(f"unknown problem {name}")
