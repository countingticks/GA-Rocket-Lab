"""Statistics for experiments: summaries, Holm-corrected Mann-Whitney tests, Cliff's delta, convergence curves."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def effect_label(d: float) -> str:
    ad = abs(d)
    return "negligible" if ad < 0.147 else "small" if ad < 0.33 else "medium" if ad < 0.474 else "large"


@dataclass
class PairResult:
    a: str
    b: str
    u: float
    p_raw: float
    p_holm: float
    delta: float
    verdict: str


def pairwise_tests(groups: dict[str, np.ndarray], alpha: float = 0.05) -> list[PairResult]:
    names = list(groups)
    pairs = list(itertools.combinations(names, 2))
    raw, us = [], []
    for a, b in pairs:
        x, y = np.asarray(groups[a], float), np.asarray(groups[b], float)
        if len(x) == 0 or len(y) == 0 or (np.ptp(np.concatenate([x, y])) == 0):
            u, p = float(len(x) * len(y) / 2), 1.0
        else:
            res = sps.mannwhitneyu(x, y, alternative="two-sided")
            u, p = float(res.statistic), float(res.pvalue)
        us.append(u)
        raw.append(p)
    adj = holm(raw) if raw else []
    out = []
    for (a, b), u, p, ph in zip(pairs, us, raw, adj):
        d = cliffs_delta(groups[a], groups[b])
        if ph < alpha:
            better = a if d > 0 else b
            verdict = f"{better} better ({effect_label(d)})"
        else:
            verdict = "no significant difference"
        out.append(PairResult(a, b, u, p, ph, d, verdict))
    return out


def kruskal(groups: dict[str, np.ndarray]) -> tuple[float, float] | None:
    arrays = [np.asarray(g, float) for g in groups.values() if len(g) > 0]
    if len(arrays) < 2 or np.ptp(np.concatenate(arrays)) == 0:
        return None
    res = sps.kruskal(*arrays)
    return float(res.statistic), float(res.pvalue)


@dataclass
class VariantSummary:
    name: str
    runs: int
    mean: float
    std: float
    median: float
    min: float
    max: float
    success_rate: float | None
    mean_episodes_to_solve: float | None
    mean_time_s: float
    on_pad_rate: float | None = None  # mean over runs of the final on-pad rate (None when not recorded)


def summarize_variant(name: str, results: list[dict]) -> VariantSummary:
    scores = np.array([r["final_score"] for r in results if r.get("final_score") is not None], dtype=float)
    solved = [r for r in results if r.get("solved")]
    have_solved_flag = any(r.get("solved") is not None for r in results)
    pads = [r["on_pad_rate"] for r in results if r.get("on_pad_rate") is not None]
    ets = [r["episodes_to_solve"] for r in solved if r.get("episodes_to_solve") is not None]
    return VariantSummary(
        name=name, runs=len(results),
        mean=float(scores.mean()) if len(scores) else math.nan,
        std=float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        median=float(np.median(scores)) if len(scores) else math.nan,
        min=float(scores.min()) if len(scores) else math.nan, max=float(scores.max()) if len(scores) else math.nan,
        success_rate=(len(solved) / len(results)) if have_solved_flag and results else None,
        mean_episodes_to_solve=float(np.mean(ets)) if ets else None,
        mean_time_s=float(np.mean([r.get("time_s", 0.0) for r in results])) if results else math.nan,
        on_pad_rate=float(np.mean(pads)) if pads else None,
    )


def convergence_curves(curves: list[tuple[np.ndarray, np.ndarray]], grid: np.ndarray) -> np.ndarray:
    """curves: per run (episodes, best-so-far values); returns (runs, len(grid)) step-interpolated values (NaN before first)."""
    out = np.full((len(curves), len(grid)), np.nan)
    for i, (x, y) in enumerate(curves):
        idx = np.searchsorted(x, grid, side="right") - 1
        ok = idx >= 0
        out[i, ok] = y[idx[ok]]
    return out


def best_so_far(values: np.ndarray) -> np.ndarray:
    """Running maximum ignoring NaN (NaN until the first finite value)."""
    out = np.full(len(values), np.nan)
    cur = -np.inf
    for i, v in enumerate(values):
        if not np.isnan(v):
            cur = max(cur, v)
        if cur > -np.inf:
            out[i] = cur
    return out
