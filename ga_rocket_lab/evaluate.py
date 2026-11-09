"""Evaluate a champion on fresh seeds (CLI `evaluate`, tests)."""

from __future__ import annotations

import numpy as np

from .champion import Champion
from .config import Config
from .ga.engine import FINAL_SEED_BASE
from .sim.snapshot import CRASHED, LANDED, OUT_OF_BOUNDS, TIMEOUT


def champion_config(champ: Champion) -> Config:
    t = champ.trained_on or {}
    return Config.from_dict({
        "problem": {"name": "lunar_lander", **{k: t[k] for k in ("gravity", "enable_wind", "wind_power", "turbulence_power") if k in t}},
        "evaluation": {"max_steps": int(t.get("max_steps", 1000))},
        "network": {"hidden": list(champ.hidden), "activation": champ.activation},
    })


def evaluate_champion(champ: Champion, episodes: int = 100, seed_base: int = FINAL_SEED_BASE) -> dict:
    from .problems.lunar_lander import LunarLander

    prob = LunarLander(champion_config(champ))
    try:
        r, oc, pad = prob.genome_episodes_full(champ.genome, [seed_base + i for i in range(episodes)])
    finally:
        prob.close()
    return {"mean": float(r.mean()), "std": float(r.std()), "landed": int((oc == LANDED).sum()),
            "on_pad": int((pad & (oc == LANDED)).sum()),
            "crashed": int((oc == CRASHED).sum()), "out_of_bounds": int((oc == OUT_OF_BOUNDS).sum()),
            "timeout": int((oc == TIMEOUT).sum()), "rewards": r}
