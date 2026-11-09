"""Copies the chosen experiment results into results/ and fills the RQ section of README.md.

Usage: python scripts/collect_results.py            (uses the newest experiments_out folder per experiment name)
The interpretation texts live in results/interpretations.json ({experiment name: markdown}) and are written by hand.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments_out"
RES = ROOT / "results"
QUESTIONS = {
    "rq1_baselines": ("RQ1 — Is the GA better than blind search?", "GA vs hill climbing vs random search at equal budget."),
    "rq2_selection": ("RQ2 — Which selection method works best?", "Roulette, rank, tournament k=2 / k=5, truncation."),
    "rq3_crossover": ("RQ3 — Does crossover help neural networks?", "None, uniform, one-point, BLX-0.5, neuron-wise."),
    "rq4_mutation": ("RQ4 — How large should the mutation be?", "σ ∈ {0.05, 0.1, 0.2, 0.5} and an exponentially decaying σ."),
    "rq5_elitism": ("RQ5 — Does elitism matter?", "Elites ∈ {0, 1, 2, 5}."),
    "rq6_generalization": ("RQ6 — Does it learn or memorise the terrain?", "Fixed vs per-generation training seeds, compared on fresh terrains."),
    "rqfast_rastrigin": ("Bonus — RQ2/RQ3 on Rastrigin (30-D, CLI only)", "Same questions on a cheap benchmark."),
}
ORDER = list(QUESTIONS)


def newest(name: str) -> Path | None:
    cands = sorted(OUT.glob(f"*_{name}"), key=lambda p: p.name)
    cands = [c for c in cands if (c / "summary.md").exists()]
    return cands[-1] if cands else None


def main() -> None:
    RES.mkdir(exist_ok=True)
    interp_file = RES / "interpretations.json"
    interp = json.loads(interp_file.read_text(encoding="utf-8")) if interp_file.exists() else {}
    blocks = []
    for name in ORDER:
        src = newest(name)
        if src is None:
            continue
        dst = RES / name
        dst.mkdir(exist_ok=True)
        for f in ("summary.md", "summary.csv", "pairwise_tests.csv", "boxplot.png", "convergence.png", "experiment.json"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        title, desc = QUESTIONS[name]
        md = (dst / "summary.md").read_text(encoding="utf-8")
        md = re.sub(r"^## .*\n", "", md, count=1)
        blocks.append(f"#### {title}\n\n*{desc}*\n\n{md.strip()}\n\n"
                      f"![boxplot](results/{name}/boxplot.png) ![convergence](results/{name}/convergence.png)\n\n"
                      + (interp.get(name, "").strip() + "\n" if interp.get(name) else ""))
    text = "\n".join(blocks) if blocks else "(results not available yet)\n"
    readme = ROOT / "README.md"
    s = readme.read_text(encoding="utf-8")
    begin, end = "<!-- RQ-RESULTS-BEGIN -->", "<!-- RQ-RESULTS-END -->"
    block = f"{begin}\n{text}\n{end}"
    if begin in s:
        s = re.sub(re.escape(begin) + r".*?" + re.escape(end), lambda m: block, s, flags=re.S)
    else:
        s = s.replace("<!-- RQ-RESULTS -->", block)
    readme.write_text(s, encoding="utf-8")
    print("collected:", [n for n in ORDER if newest(n)])


if __name__ == "__main__":
    main()
