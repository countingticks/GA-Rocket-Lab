# Decisions

Running log of decisions not covered by SPEC.md.

## M0
- Environment: Windows 11, Python 3.13.16, uv 0.13.1, gymnasium 1.4.0 + Box2D 2.3.10 wheel (no swig), PySide6 6.12.0.
- Spike confirmed everything in SPEC §5: same seed => identical terrain; setting `gravity/enable_wind/wind_power/turbulence_power` on `env.unwrapped` before `reset()` takes effect (world gravity updated, `wind_idx` created); `sky_polys` has 10 polygons (11 terrain points); `lander.awake == False` with `reward == +100` means landed; `game_over` marks crash. Raw speed ~20k env steps/s single thread (random actions). No spec deviations.
- Build backend hatchling added to pyproject so `uv run ga-rocket-lab` installs the console script.
