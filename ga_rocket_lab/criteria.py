"""The "solved" success criterion, shared by the engine, the UI and the experiment runner.

Standard Gymnasium: mean return >= threshold. With `evaluation.require_on_pad` (LunarLander only) the share of
episodes that end LANDED on the pad must also reach `evaluation.min_on_pad_rate`.
"""

from __future__ import annotations

import math

from .config import Config


def needs_pad(cfg: Config) -> bool:
    return bool(cfg.evaluation.require_on_pad) and cfg.problem.name == "lunar_lander"


def pad_ok(cfg: Config, on_pad_rate: float | None) -> bool:
    """True when the on-pad condition holds (or does not apply)."""
    if not needs_pad(cfg):
        return True
    if on_pad_rate is None or (isinstance(on_pad_rate, float) and math.isnan(on_pad_rate)):
        return False
    return on_pad_rate + 1e-9 >= cfg.evaluation.min_on_pad_rate


def is_solved(cfg: Config, score: float | None, on_pad_rate: float | None, threshold: float | None) -> bool | None:
    """None when the problem has no threshold; otherwise score and (if required) on-pad rate both pass."""
    if threshold is None:
        return None
    if score is None or math.isnan(score) or score < threshold:
        return False
    return pad_ok(cfg, on_pad_rate)
