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


def champion_better(cfg: Config, score: float, on_pad_rate: float | None,
                    best_score: float, best_on_pad_rate: float | None) -> bool:
    """Does a validated candidate replace the current champion?

    With the on-pad requirement on, the order is lexicographic: a candidate that reaches `min_on_pad_rate` always
    beats one that does not; within the same class the higher mean validation return wins. With it off: score only.
    Only picks the run's result; the GA's selection and fitness never see this.
    """
    if needs_pad(cfg):
        cand_ok, best_ok = pad_ok(cfg, on_pad_rate), pad_ok(cfg, best_on_pad_rate)
        if cand_ok != best_ok:
            return cand_ok
    return score > best_score


def is_solved(cfg: Config, score: float | None, on_pad_rate: float | None, threshold: float | None) -> bool | None:
    """None when the problem has no threshold; otherwise score and (if required) on-pad rate both pass."""
    if threshold is None:
        return None
    if score is None or math.isnan(score) or score < threshold:
        return False
    return pad_ok(cfg, on_pad_rate)
