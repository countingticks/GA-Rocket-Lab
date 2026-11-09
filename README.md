# GA Rocket Lab

A desktop application in which a **genetic algorithm written from scratch** trains a **neural network written from
scratch (NumPy)** to land rockets in Gymnasium's **LunarLander-v3**. The whole population is drawn at the same time on
the same terrain, so you can *see* selection, crossover and mutation at work. Course: *Sisteme Evolutive* (Evolutionary
Systems), topic: **Genetic Algorithms**.

> The message of the project: *"Which design decisions of a GA matter, and how much?"* — on a problem with no gradient
> and no labels (neuroevolution). Every claim is backed by 30-run experiments with Mann–Whitney / Holm statistics.

No GA / evolutionary library is used (no DEAP, PyGAD, neat-python …) and no PyTorch / TensorFlow: the GA
(`ga_rocket_lab/ga/`) and the MLP (`ga_rocket_lab/nn/mlp.py`) are plain NumPy.

![Training at 1×](docs/screenshots/02_running.png)

## 1. Install and run

Requirements: Windows / Linux / macOS, [uv](https://docs.astral.sh/uv/), Python 3.13 (uv fetches it).
`gymnasium[box2d]==1.4.0` resolves to a prebuilt Box2D wheel, no `swig` or compiler is needed.

```bash
uv sync
uv run ga-rocket-lab
```

Other commands:

```bash
uv run python -m ga_rocket_lab.cli train presets/default.json
uv run python -m ga_rocket_lab.cli train presets/default.json -o population_size=100 -o mutation.sigma=0.1
uv run python -m ga_rocket_lab.cli experiment presets/rq2_selection.json --workers 8
uv run python -m ga_rocket_lab.cli champion runs/<run_folder> --out champions/my_champ.json
uv run python -m ga_rocket_lab.cli evaluate champions/ga_p100_k1_sigma0.2.json --episodes 200
uv run pytest
```

`runs/` (every training run) and `experiments_out/` are git-ignored; `champions/`, `presets/`, `results/` are committed.

## 2. The application

### Train mode

| Area | What it does |
|---|---|
| **Settings** (left) | Collapsible groups + a *Basic / Advanced* switch. Every row has a tooltip. Invalid input is outlined in red and disables Start. |
| **SimView** (top right) | All rockets on the same terrain. White = crowd, blue = elites, orange = best individual of the *previous* generation, green outline = landed, red = crashed (fades out). *Show: All / Elites / Best*. |
| **Stats bar** | BEST, MEAN, BEST EVER, VAL (last validation), EVALS (episodes so far), TIME, σ. Values ≥ 200 are green. |
| **Tabs** | *Fitness* (best / mean / worst / best-ever / validation, "solved" line, markers for parameter changes), *Diversity*, *Network* (live activations), *Runs* (all saved runs, overlay on the fitness chart). |
| **Transport bar** | Start · Pause/Resume · Next gen · Stop · Reset, speed **1× / 4× / 16× / Turbo**, Replay of the best individual of any generation. |

**States**: Idle → Running ⇄ Paused → Finishing → Finished (+ Replay). Settings are editable in Idle, locked while
Running, and while **Paused** only the *operator* settings can be changed (**parameter control**): selection, crossover,
mutation, elitism, max generations, target fitness, stagnation. Changed fields get a yellow outline; on Resume the change
takes effect from the next generation, is drawn as a dotted vertical line (e.g. `σ 0.2→0.05`) on the charts, saved in
`changes.json`, and the run shows *⚠ tweaked* in the Runs tab. Population, network, evaluation protocol, seed and
environment stay locked after Start (that would be a different experiment).

**Speed**: 1× = 50 simulation steps per second, 4× = 200, 16× = 800 (drawing is capped at 60 FPS). **Turbo** simulates
as fast as possible without drawing; graphs update every generation. Switching Turbo ↔ 1× works at any moment.

**Replay**: while Paused or Finished, pick a generation and press *R*: the same SimView shows only that generation's best
individual on that generation's terrain (or on a validation terrain) with a banner and *Exit replay (Esc)*.

**Runs**: every run is saved automatically in `runs/<time>_<name>/` (`config.json`, `changes.json`, `stats.csv`,
`hall_of_fame.npy`, `summary.json`, `best.json`). Tick up to six runs (or double-click) to overlay their best-ever curves
on the Fitness chart. Right click: rename, load config into the panel, save as champion, show changes, open folder, delete.

### Champion mode

Press **Champion** (allowed in Idle / Paused / Finished). Tick up to 6 champions from `champions/` (or add files, or add
the best individual of the current run): every champion flies in its own environment on the **same seed**. Options:
new terrain each episode (with a counter), a **crowd of random generation-0 rockets** (default 49) for contrast, and
**weather** (gravity, wind, turbulence) that applies from the next episode or immediately with *Apply now*. The results
table shows `Landed x/y` and the mean score per champion for the current weather. This is the mode to use in the
live presentation.

### Experiment window (Ctrl+E)

A separate window to compare design decisions rigorously: **Setup** (base config, variants, sweeps, runs per variant,
equal budget in episodes or generations, workers), **Progress** (per-variant bars, ETA, Cancel) and **Results**
(summary table, boxplot, convergence with IQR band, pairwise Mann–Whitney U with Holm correction and Cliff's δ,
Kruskal–Wallis). Everything is saved to `experiments_out/<time>_<name>/` and can be re-opened later
(*Experiment → Open past experiment…*).

### Keyboard shortcuts

`Space` start / pause / resume · `N` next generation · `Ctrl+.` stop · `Ctrl+R` reset · `1 2 3 4` speed 1× 4× 16× Turbo ·
`R` replay · `Esc` exit replay · `Ctrl+O` / `Ctrl+S` load / save config · `Ctrl+E` experiment window.
(*Help → Shortcuts* lists them.)

## 3. How it works

### The problem and the network

Each rocket is controlled by an MLP `8 → 16 → 4` (tanh, 212 weights and biases — the genome). Inputs are the 8
LunarLander observations (x, y, vx, vy, angle, angular velocity, two leg contacts), the output is the `argmax` over the
four actions (noop, left engine, main engine, right engine). Fitness = mean episode reward; the problem is *solved* at
200. There are no gradients: the GA only sees the score.

### The genetic algorithm (generational, with elitism)

```
population = random networks
repeat for each generation:
    evaluate everyone on the same terrain(s)        # same seeds for the whole generation
    keep the best E individuals unchanged (elites)
    select parents -> crossover (with probability `rate`) -> mutate
    every `val_every` generations: validate the best individual on 20 fresh terrains
final score = best-validated individual on 100 further fresh terrains
```

| Operator | Options |
|---|---|
| **Selection** | *Roulette* (∝ shifted fitness), *Linear rank* (pressure s), *Tournament* (size k), *Truncation* (top τ), *Random* (no pressure, control) |
| **Crossover** | *None*, *One-point*, *Two-point*, *Uniform* (p_swap), *Arithmetic*, *BLX-α*, *SBX* (η), *Neuron-wise* (swaps whole neurons = incoming weights + bias) |
| **Mutation** | *Gaussian* (p_m, σ; σ schedule constant / linear / exponential; optional gene clipping), *Uniform reset*, *None* |
| **Elitism** | E best individuals copied unchanged (they are re-evaluated every generation on the new terrain) |
| **Baselines** | *Random search* (P fresh random networks per generation) and *Hill climbing* — same evaluation budget as the GA |

Hill-climbing note: the lockstep simulator evaluates one generation at once, so a "generation" of hill climbing
evaluates the current parent (re-evaluated on this generation's terrain) plus P−1 Gaussian mutants of it and keeps the best
if it is at least as good as the parent — a (1 + (P−1)) hill climber. It uses the same number of evaluations per
generation as the GA.

Everything is deterministic: the same config and seed (with no parameter changes) give the identical history.
Episode seeds are derived from `(run seed, generation, k)`; validation seeds are `1 000 000 + i`, final seeds
`1 100 000 + i`, champion-mode seeds `2 000 000 + i`.

### Architecture

```
ga_rocket_lab/
  config.py        frozen dataclasses, JSON, validation, tweakable keys
  ga/              engine, selection, crossover, mutation, baselines, diversity, history   (no Qt, no Gymnasium)
  nn/mlp.py        vectorised MLP (whole population in one einsum)                          (no Qt, no Gymnasium)
  problems/        LunarLander (+ snapshots for drawing), CartPole & Rastrigin (tests/CLI)  (no Qt)
  sim/             lockstep population runner, snapshots
  session.py       engine + problem + on-disk recording; used by CLI, experiments and UI
  champion.py      champion files
  experiments/     runner (process pool), stats, report
  ui/              main window, panels, SimView, charts, workers, experiment window
```

The UI never touches the GA directly: a `QThread` worker runs the engine and talks to the window only through Qt
signals (`frame`, `generation_done`, `state_changed`, `run_finished`, `progress`, `error`).

## 4. Results

### 4.1 The pre-trained champions

Trained from the CLI with `presets/train/*.json` (all converge to *solved*):

| File | Setup | Final score (100 terrains) | Independent check (200 other terrains) |
|---|---|---|---|
| `champions/ga_p100_k1_sigma0.2.json` | P=100, K=1, tournament k=3, uniform crossover, Gaussian p_m=0.05 σ=0.2, 5 elites, 400 generations | **267.8** | mean 271.6 ± 66.1, 195/200 landed |
| `champions/ga_p100_k3_sigma_exp.json` | P=100, K=3, σ=0.15 with exponential decay, 400 generations | **264.7** | mean 270.2 ± 48.7, 189/200 landed |
| `champions/ga_p150_k3_sigma0.1.json` | P=150, K=3, σ=0.1, 300 generations | **268.4** | mean 262.6 ± 63.1, 183/200 landed |

(A run with P=100 and 400 generations takes about 8–9 minutes on a 16-core desktop, one process.)

### 4.2 Research questions (30 runs per variant, equal budget)

Budget: **20 000 training episodes per run** (P=50 × 400 generations, K=1), 30 runs per variant (seeds 1000–1029, the same
for all variants), final score = best-validated individual on 100 fresh terrains. Statistics: Mann–Whitney U (two-sided)
with Holm correction, Cliff's δ as effect size, Kruskal–Wallis across variants.

<!-- RQ-RESULTS-BEGIN -->
#### RQ1 — Is the GA better than blind search?

*GA vs hill climbing vs random search at equal budget.*

Runs per variant: 30. Score = mean reward of the best-validated individual on 100 fresh terrains.

| Variant | Runs | Mean ± std | Median | Min | Max | Success rate | Episodes to solve | Mean time |
|---|---|---|---|---|---|---|---|---|
| Genetic Algorithm | 30 | 156.9 ± 117.2 | 211.2 | -61.0 | 272.8 | 53% | 8519 | 376 s |
| Hill Climbing | 30 | -14.6 ± 93.6 | -31.1 | -158.3 | 178.1 | 0% | – | 254 s |
| Random Search | 30 | -64.7 ± 30.0 | -65.9 | -129.1 | 27.3 | 0% | – | 169 s |

Kruskal–Wallis across variants: H = 44.89, p = 1.789e-10.

Pairwise Mann–Whitney U (two-sided, Holm-corrected):

| A | B | U | p (Holm) | Cliff's δ | Verdict |
|---|---|---|---|---|---|
| Genetic Algorithm | Hill Climbing | 781 | 0.0000 | +0.74 | Genetic Algorithm better (large) |
| Genetic Algorithm | Random Search | 876 | 0.0000 | +0.95 | Genetic Algorithm better (large) |
| Hill Climbing | Random Search | 575 | 0.0657 | +0.28 | no significant difference |

![boxplot](results/rq1_baselines/boxplot.png) ![convergence](results/rq1_baselines/convergence.png)


<!-- RQ-RESULTS-END -->

### 4.3 Performance

With P = 50 and K = 1, Turbo mode needs about 0.3–1 s per generation (early generations are short because rockets crash
quickly; late generations are longer because they fly for up to 1000 steps). The raw simulator speed is about
20 000 Box2D steps per second per core.

## 5. Live-demo guide (what to press, in which order)

1. `uv run ga-rocket-lab` — the window opens maximised; the left panel shows the default configuration (Advanced is off).
2. **Champion mode first** (it always works): click **Champion**, tick one or two champions, speed **1×**. Show the crowd
   of random generation-0 rockets crashing while the champion lands; point at `Landed x/y` growing, switch to the
   **Network** tab to show the 212 numbers lighting up. Tick *Wind*, press **Apply now** to show it adapts (or not).
3. **Back to Train**, load `presets/demo_fast.json` (*Load preset ▾*), choose **16×** and press **Space**. Explain the
   colours (crowd / elites / best) and the **Fitness** tab. Switch to 1× for a moment to watch a generation.
4. **Parameter control**: press **Space** to pause, change σ (Mutation) or the selection method, press **Space** again:
   a dotted marker appears on the chart and the run is flagged *⚠ tweaked* in **Runs**.
5. **Turbo** (key `4`) to let it run, then **Stop** → the final score appears; **Replay** (key `R`) the best individual.
6. Open **Experiment → Open past experiment…** (or `Ctrl+E`) and show the results of the research questions.

## 6. Tests

`uv run pytest` runs the unit tests (operators, determinism, parameter control, MLP, champion files, experiment
statistics, Holm) and offscreen UI smoke tests (a complete train / pause / tweak / stop / replay flow, champion mode and
the experiment window).

## 7. Known limitations and future work

- The UI trains LunarLander only (CartPole and Rastrigin exist for tests and the CLI).
- Hill climbing is the batch (1 + (P−1)) variant described above, not a strictly sequential (1+1).
- Per-generation terrains make *best of generation* and *best ever* optimistic (lucky terrains); that is why the
  application validates and reports the final score on fresh terrains.
- Future work (outside the scope of this project): NEAT-style topology evolution, evolution strategies (OpenAI-ES,
  CMA-ES), policy-gradient RL (PPO / DQN) as an external reference.

## 8. References

- X. Yu, M. Gen — *Introduction to Evolutionary Algorithms*, Springer, 2010.
- A. E. Eiben, R. Hinterding, Z. Michalewicz — *Parameter control in evolutionary algorithms*, IEEE TEC, 1999.
- K. Deb, R. B. Agrawal — *Simulated binary crossover for continuous search space*, 1995; L. Eshelman, J. D. Schaffer — BLX-α, 1993.
- K. Stanley, R. Miikkulainen — *NEAT*, 2002; F. P. Such et al. — *Deep Neuroevolution*, 2017; T. Salimans et al. — *Evolution Strategies as a Scalable Alternative to RL*, 2017.
- Gymnasium LunarLander: https://gymnasium.farama.org/environments/box2d/lunar_lander/
