# Decisions

Running log of decisions not covered by SPEC.md.

## M0
- Environment: Windows 11, Python 3.13.16, uv 0.13.1, gymnasium 1.4.0 + Box2D 2.3.10 wheel (no swig), PySide6 6.12.0.
- Spike confirmed everything in SPEC §5: same seed => identical terrain; setting `gravity/enable_wind/wind_power/turbulence_power` on `env.unwrapped` before `reset()` takes effect (world gravity updated, `wind_idx` created); `sky_polys` has 10 polygons (11 terrain points); `lander.awake == False` with `reward == +100` means landed; `game_over` marks crash. Raw speed ~20k env steps/s single thread (random actions). No spec deviations.
- Build backend hatchling added to pyproject so `uv run ga-rocket-lab` installs the console script.

## M1
- `Config.problem.dim` added (Rastrigin dimension); `evaluation.*` etc. unchanged. `mutation.clip` holds w_max (null = off).
- Engine loop: pending tweaks are applied at the start of the next generation, and also right after a generation finishes (so max_generations/target tweaks made during the last generation count). `ConfigChange.gen` = first generation affected. Breeding for generation g happens at the start of g (after tweaks), so a σ change affects the very next children.
- An interrupted evaluation (Stop mid-generation) is discarded and not recorded.
- Hill climbing: lockstep evaluates a whole generation at once, so a generation = parent (re-evaluated, index 0) + P-1 Gaussian mutants of it; the parent is replaced by the best if >= parent. Equal budget (P evals/gen), mutation only. Effectively a (1+λ) hill climber with λ=P-1; the UI name stays "Hill Climbing (1+1)" per the spec. Will be stated in the README.
- `Problem` gained `init_scale` and `score_genome(genome, seeds)` (used for validation/final score; lets LunarLander batch many seeds of one genome). `EvalResult.aborted` flags a Stop.
- Diversity sampling uses its own RNG stream (SeedSequence([seed, 7777, gen])) so it never perturbs the evolution stream.
- Final score: validation is also run on the last evaluated best-of-generation if it was not validated, then the best-validated genome gets `final_episodes` fresh seeds.
- `session.RunSession` is the single place that couples engine + recorder + `best.json`; CLI, experiments and the UI worker use it.

## M2
- `sim/population_runner.Lockstep` is a stepping API (reset/step) shared by training (`problems/gym_control.py`) and, later, Champion mode with several networks.
- LunarLander outcome classification: `not lander.awake` -> landed; else `|x| >= 1` -> out_of_bounds; else crashed; truncation -> timeout. Terrain polyline = first point of each `sky_polys` entry + last point of the last one (11 points).
- Snapshot building is requested through an optional `on_step.want()` hook (plus always on the last step), so Turbo/high speeds don't pay for snapshots that would not be drawn.
- Long LunarLander trainings are launched from `presets/train/*.json` via the CLI (see README for the chosen champion settings).
- CartPole preset: hidden=[8], target 475 on validation; seeds 0-4 all reach val 500 in <= 11 generations.

## M2 (results)
- Champion training (P=100, K=1, 400 generations, tournament k=3, uniform crossover 0.8, Gaussian p_m=0.05 sigma=0.2 constant, 5 elites, seed 1; `presets/train/champ_a.json`): final score **267.8** (100 fresh seeds), independent re-evaluation on 200 other seeds: mean 271.6 ± 66.1, 195/200 landed. Saved as `champions/ga_p100_k1_sigma0.2.json`. Training took ~8.5 min on this machine (16 cores, one process).
- `presets/demo_fast.json` (P=60, 3 elites, sigma 0.15 exponential decay to 0.04): with Turbo ~0.4-0.5 s per generation; convergence is visible after ~60-100 generations but noisy (K=1 per-generation terrains); a 1x/4x demo should therefore use the pre-trained champion plus a short live training at 16x/Turbo. Fixed seed policy makes a population learn *one* terrain quickly (37/60 landed after 60 gens) but it does not generalise (final score < 0): that is RQ6.
- Performance: P=50, K=1 early generations ~0.25 s, later (longer flights) ~0.5-1 s; well inside the "<= ~3 s per generation" target.

## M3 / M4
- Worker = QThread with a `checkpoint()` called after every simulation step (used both as `should_stop`): handles pause (blocks), speed pacing (1x = 50 steps/s), stop. Turbo = no pacing and no snapshots (`on_step.want()` returns False). Switching Turbo <-> 1x takes effect immediately mid-generation (snapshots are requested lazily), so no restart-at-next-generation is needed.
- Pause is possible mid-generation in every speed; tweaks applied on Resume become effective at the next generation boundary (engine records `ConfigChange(gen = next generation)`).
- "Next gen" resumes the paused worker, which pauses itself after the generation finishes; the UI follows the worker's `state_changed` signal.
- Idle SimView shows generation 0 of the current panel config (same seed => same population/terrain as the real Start); rebuilt (debounced) when seed/pop/network/environment change.
- Run rename only edits `name` in `summary.json` (the folder name keeps its original suffix).
- Closing during a run: "Stop & save" waits for the final evaluation; "Discard" deletes the run folder.
- UI tests run offscreen (`tests/test_ui.py`); `scripts/ui_harness.py` renders real screenshots on the Windows platform for visual checks.

## M5
- Champion mode runs in `ChampionWorker`: one `Lockstep` with one `Group` per champion (own MLP) plus one crowd group (random genomes, fixed RNG seed 0, architecture of the first ticked champion). Seeds: `2_000_000 + episode counter`; with "New terrain" off the same seed repeats.
- Weather edits are pushed to the worker immediately but only applied at the next episode start (the panel shows "Applies on next episode" until the worker reports it); [Apply now] aborts the current episode (not counted). Counters reset when the weather really changes.
- Any change of the ticked champions / crowd settings restarts the champion worker (counters reset). Turbo is disabled in Champion mode (switches to 16x on entry).
- Stats bar in Champion mode: Episode + (Landed, Mean) for the first three ticked champions; the left-panel results table lists all ticked champions.
- Network view: Train = best individual of the previous generation (live activations unless Turbo), Replay = replayed genome, Champion = combo to choose which champion.
- Champions exported from the long runs: `ga_p100_k1_sigma0.2` (final 267.8), `ga_p100_k3_sigma_exp` (264.7), `ga_p150_k3_sigma0.1` (268.4); independent 200-episode checks: 271.6 / 270.2 / 262.6 mean reward.

## M6
- `matplotlib` added as a dependency: `boxplot.png` / `convergence.png` are written headlessly (Agg, dark style); the Results tab shows those same PNGs.
- Experiment seeds: run `i` of every variant uses seed `1000 + i` (paired across variants). target_fitness / stagnation are forced off; `max_generations = ceil(budget / (P*K))` in episode mode, so the budget is respected within one generation. A run's finished state is `result.json`: re-running into the same folder skips finished runs.
- Convergence plot = mean (+ IQR band over runs) of the *best validation score so far* vs training episodes (validation, not best-of-generation, because per-generation terrains make raw best-ever optimistic).
- "Episodes to solve" = training episodes used when the first validation >= 200 occurred (only in runs that ended solved).
- `Variant.group` (optional): variants are only compared with the same group (used by `rqfast_rastrigin`: Selection vs Crossover). Holm and Kruskal–Wallis are per group.
- Hill climbing in the experiments is the (1+(P-1)) batch hill climber described in M1.
- RQ budget: 20 000 training episodes per run (P=50 x 400 generations), 30 runs per variant; the ExperimentWindow estimate uses `sec_per_episode` stored in QSettings after the first finished experiment (default 0.007 s).
- RQ1–RQ6 on LunarLander are launched with `scripts/run_all_rq.sh`; outputs in `experiments_out/` (git-ignored); chosen results copied to `results/`.

## UI redesign (docs/ui-redesign/UI_SPEC.md)
- **Look.** Tokens in `ui/theme.py`, one template `ui/style.qss` applied once in `apply_theme`; no `setStyleSheet`, `QIcon` or glyph anywhere in `ui/`. Variants are dynamic properties (`variant`, `tone`, `role`, `changed`, `locked`, …) followed by `set_variant()` (unpolish/polish). The property for compact controls is called `dense`, **not** `size`: a `[size="sm"]` selector compares the real `QWidget::size` property and never matches.
- **Fonts.** Geist (Regular/Medium/SemiBold) and Geist Mono (Regular/Medium) v1.9.2 from the official `vercel/geist-font` release, with `OFL.txt`, in `ui/fonts/`. If registering them fails the UI falls back to Segoe UI / Consolas and logs a warning. Application font = Geist 13 px; the stylesheet only sets fonts where a role differs, because a stylesheet font rule would override `setFont` (hero score uses −4% letter spacing, which QSS cannot express).
- **Controls that QSS cannot draw** are painted widgets in `ui/widgets.py` (checkbox tick, toggle switch, combo chevron, pills, legend swatches): they are not icons. Spin boxes have no buttons (`::up-button` zero-sized, text margins on the inner line edit) and only react to the wheel while focused, so scrolling the drawer never edits a value.
- **Locked ≠ disabled.** While Running every field is read-only (`setReadOnly` / `locked`), never disabled, so text stays readable. Paused: Selection, Crossover, Mutation and Elitism are editable; the rest is one folded line. `max_generations` is therefore no longer editable while paused (SPEC §4 lists only the four groups); target fitness and stagnation (Advanced) sit in the Elitism group so they stay tweakable.
- **Drawer.** Open in Idle at start-up and after *New run*, closes on Start / Resume / replay. Esc is one shortcut with priority: close the drawer, else leave replay, else dismiss the result card (the *Exit replay* menu item has no shortcut of its own, to avoid an ambiguous Esc).
- **Header.** Laid out by hand (`HeaderBar` zones) so the mode pills are always centred; at 1280 px the right zone (Train actions) clears the pills by ~4 px. Shortcuts survive because every `QAction` is also added to the window.
- **Primary button.** One pill: Start / Pause / Resume / *New run* (Finished). Space triggers it in every state. During a replay the header shows the previous state's label but is disabled (use *Done* / Esc first).
- **Replay.** Triggered by clicking the Progress chart (Paused/Finished/Replay), `R` (last generation) or Menu → Run → Replay generation…. The side column keeps the user's chart tab (the Network tab is live during a replay if selected) and the score card shows the replayed generation's numbers.
- **Result card.** *Save as champion* asks for a name and writes `champions/<name>.json`, adds it to the Champions list (unticked) and toasts `Saved as champion`. "Solved at generation N" = first generation whose validation score was ≥ 200. The toast is lifted above the result card while it is shown.
- **Idle scene.** Generation 0 is drawn where it spawns (they cannot "stand on the pad" without a different simulation); HUD `Ready · N rockets`.
- **Runs page.** `Interrupted` is computed on every reload (status `running` and not this app's live run); `summary.json` on disk is not rewritten. Result text: Training / Interrupted / Error / Solved / Stopped / Not solved, + ` · changed` (FLARE) for tweaked runs. Comparison chart has its own widget (the old fitness overlay is gone).
- **Experiment window.** Box plot is painted natively (best variant by median in FLARE); the matplotlib PNGs are still written (the convergence PNG is shown under *Details*). New optional `question` field in experiment presets (`Experiment.question`, added to `rq1`–`rq6` and `rqfast`); the header falls back to the experiment name. The header's right text is wall time when the experiment ran in this window, otherwise `of compute` (sum of run times).
- **Screenshots.** `scripts/make_screenshots.py` (1:1 pixels via `QT_ENABLE_HIGHDPI_SCALING=0`, 1920×1080) writes the ten files named in §10; the last one runs a small real experiment (4 variants × 6 runs, budget 120 episodes, so all scores are low) into a temp folder.
