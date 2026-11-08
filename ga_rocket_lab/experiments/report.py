"""Experiment analysis: summary table, pairwise tests, figures, Markdown (SPEC 9.3)."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..ga.history import read_stats_csv  # noqa: E402
from .runner import load_results, slug  # noqa: E402
from .stats import (PairResult, VariantSummary, best_so_far, convergence_curves, kruskal, pairwise_tests,  # noqa: E402
                    summarize_variant)

class theme:  # noqa: N801  (figure colours kept local so reports never depend on the UI theme)
    PANEL = "#1C1F24"
    BG = "#14161A"
    SURFACE = "#23272E"
    BORDER = "#2F343C"
    TEXT = "#E6E8EB"
    MUTED = "#9AA3AD"
    OK = "#3DDC84"
    SERIES_COLORS = ["#FF8C1A", "#5AB0FF", "#3DDC84", "#C77DFF", "#FFD84D", "#FF5A9E"]


PALETTE = theme.SERIES_COLORS + ["#4DD0E1", "#A1887F", "#AED581", "#7986CB", "#BA68C8", "#90A4AE"]


@dataclass
class Analysis:
    name: str
    partial: bool
    summaries: list[VariantSummary]
    scores: dict[str, np.ndarray]
    tests: list[PairResult]
    kruskal: list[tuple[str, float, float]]  # (group label, H, p)
    expected_runs: int
    threshold: float | None
    out_dir: Path


def analysis_of(out_dir: Path) -> Analysis:
    exp = json.loads((out_dir / "experiment.json").read_text(encoding="utf-8"))
    results = load_results(out_dir)
    summaries = [summarize_variant(n, rs) for n, rs in results.items()]
    scores = {n: np.array([r["final_score"] for r in rs if r.get("final_score") is not None], dtype=float)
              for n, rs in results.items()}
    groups: dict[str, dict[str, np.ndarray]] = {}
    for v in exp["variants"]:
        if len(scores.get(v["name"], [])):
            groups.setdefault(v.get("group", ""), {})[v["name"]] = scores[v["name"]]
    tests: list[PairResult] = []
    kw: list[tuple[str, float, float]] = []
    for g, members in groups.items():
        if len(members) >= 2:
            tests += pairwise_tests(members)
            k = kruskal(members)
            if k:
                kw.append((g, k[0], k[1]))
    total = sum(len(r) for r in results.values())
    base = exp.get("resolved", {})
    first = next(iter(base.values()), {})
    thr = {"lunar_lander": 200.0, "cartpole": 475.0}.get(first.get("problem", {}).get("name", ""), None)
    return Analysis(exp["name"], total < exp["runs"] * len(exp["variants"]), summaries, scores, tests, kw,
                    exp["runs"], thr, out_dir)


def _style():
    plt.rcParams.update({
        "figure.facecolor": theme.PANEL, "axes.facecolor": theme.BG, "axes.edgecolor": theme.BORDER,
        "axes.labelcolor": theme.TEXT, "xtick.color": theme.MUTED, "ytick.color": theme.MUTED, "text.color": theme.TEXT,
        "grid.color": theme.BORDER, "axes.grid": True, "grid.alpha": 0.6, "legend.facecolor": theme.SURFACE,
        "legend.edgecolor": theme.BORDER, "font.size": 10,
    })


def boxplot_png(a: Analysis, path: Path) -> None:
    _style()
    names = [n for n in a.scores if len(a.scores[n])]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(names) + 2), 4.5), dpi=110)
    if names:
        bp = ax.boxplot([a.scores[n] for n in names], patch_artist=True, tick_labels=names, widths=0.55,
                        medianprops={"color": theme.TEXT, "linewidth": 1.8}, flierprops={"markeredgecolor": theme.MUTED})
        for i, box in enumerate(bp["boxes"]):
            box.set_facecolor(PALETTE[i % len(PALETTE)])
            box.set_alpha(0.75)
            box.set_edgecolor(theme.TEXT)
        for i, n in enumerate(names):
            ax.scatter(np.random.default_rng(i).normal(i + 1, 0.04, len(a.scores[n])), a.scores[n], s=8,
                       color=theme.TEXT, alpha=0.5, zorder=3)
    if a.threshold is not None:
        ax.axhline(a.threshold, color=theme.OK, linestyle=":", linewidth=1.5)
        ax.text(0.99, a.threshold, " solved", color=theme.OK, va="bottom", ha="right", transform=ax.get_yaxis_transform())
    ax.set_ylabel("Final score")
    ax.set_title(f"{a.name}: final score per variant" + (" (partial)" if a.partial else ""))
    plt.setp(ax.get_xticklabels(), rotation=20 if len(names) > 4 else 0, ha="right" if len(names) > 4 else "center")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def convergence_data(out_dir: Path, variant: str, n_grid: int = 200, max_ep: int | None = None):
    """Best-so-far validation score vs episodes, per run, as (grid, matrix runs x grid)."""
    folder = out_dir / "runs" / slug(variant)
    curves = []
    for sub in sorted(folder.iterdir()) if folder.exists() else []:
        f = sub / "stats.csv"
        if f.exists():
            st = read_stats_csv(f)
            x = np.array([s.evals_total for s in st], dtype=float)
            v = best_so_far(np.array([s.val_score for s in st], dtype=float))
            ok = ~np.isnan(v)
            if ok.any():
                curves.append((x[ok], v[ok]))
    if not curves:
        return None
    top = max_ep or max(c[0][-1] for c in curves)
    grid = np.linspace(min(c[0][0] for c in curves), top, n_grid)
    return grid, convergence_curves(curves, grid)


def convergence_png(a: Analysis, path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=110)
    max_ep = None
    for n in a.scores:
        d = convergence_data(a.out_dir, n)
        if d is not None:
            max_ep = max(max_ep or 0, d[0][-1])
    for i, n in enumerate(a.scores):
        d = convergence_data(a.out_dir, n, max_ep=max_ep)
        if d is None:
            continue
        grid, m = d
        with np.errstate(all="ignore"):
            mean = np.nanmean(m, axis=0)
            q1, q3 = np.nanpercentile(m, 25, axis=0), np.nanpercentile(m, 75, axis=0)
        c = PALETTE[i % len(PALETTE)]
        ax.plot(grid, mean, color=c, label=n, linewidth=2)
        ax.fill_between(grid, q1, q3, color=c, alpha=0.15)
    if a.threshold is not None:
        ax.axhline(a.threshold, color=theme.OK, linestyle=":", linewidth=1.2)
    ax.set_xlabel("Training episodes (evaluations)")
    ax.set_ylabel("Best validation score so far")
    ax.set_title(f"{a.name}: convergence (mean, IQR band)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _f(v: float | None, fmt: str = "{:.1f}") -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)


def summary_rows(a: Analysis) -> list[list[str]]:
    return [[s.name, str(s.runs), f"{_f(s.mean)} ± {_f(s.std)}", _f(s.median), _f(s.min), _f(s.max),
             "–" if s.success_rate is None else f"{100 * s.success_rate:.0f}%",
             _f(s.mean_episodes_to_solve, "{:.0f}"), _f(s.mean_time_s, "{:.0f} s"),
             "–" if s.on_pad_rate is None else f"{100 * s.on_pad_rate:.0f}%"] for s in a.summaries]


SUMMARY_HEADER = ["Variant", "Runs", "Mean ± std", "Median", "Min", "Max", "Success rate", "Episodes to solve", "Mean time", "On pad"]
TEST_HEADER = ["A", "B", "U", "p (Holm)", "Cliff's δ", "Verdict"]


def test_rows(a: Analysis) -> list[list[str]]:
    return [[t.a, t.b, f"{t.u:.0f}", f"{t.p_holm:.4f}", f"{t.delta:+.2f}", t.verdict] for t in a.tests]


def markdown(a: Analysis) -> str:
    def table(header: list[str], rows: list[list[str]]) -> str:
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(lines)

    parts = [f"## {a.name}" + (" (partial results)" if a.partial else ""), "",
             f"Runs per variant: {a.expected_runs}. Score = mean reward of the best-validated individual on 100 fresh terrains.", "",
             table(SUMMARY_HEADER, summary_rows(a)), ""]
    for g, h, p in a.kruskal:
        parts += [f"Kruskal–Wallis{' (' + g + ')' if g else ''} across variants: H = {h:.2f}, p = {p:.4g}.", ""]
    if a.tests:
        parts += ["Pairwise Mann–Whitney U (two-sided, Holm-corrected):", "", table(TEST_HEADER, test_rows(a)), ""]
    return "\n".join(parts)


def analyze(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    a = analysis_of(out_dir)
    paths = []
    p = out_dir / "summary.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(SUMMARY_HEADER)
        w.writerows(summary_rows(a))
    paths.append(p)
    p = out_dir / "pairwise_tests.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["A", "B", "U", "p_raw", "p_holm", "cliffs_delta", "verdict"])
        for t in a.tests:
            w.writerow([t.a, t.b, t.u, t.p_raw, t.p_holm, t.delta, t.verdict])
    paths.append(p)
    p = out_dir / "summary.md"
    p.write_text(markdown(a), encoding="utf-8")
    paths.append(p)
    boxplot_png(a, out_dir / "boxplot.png")
    paths.append(out_dir / "boxplot.png")
    convergence_png(a, out_dir / "convergence.png")
    paths.append(out_dir / "convergence.png")
    return paths
