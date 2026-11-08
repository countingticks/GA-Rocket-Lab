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
