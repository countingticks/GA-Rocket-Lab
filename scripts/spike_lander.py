"""M0 spike: verify the Gymnasium LunarLander internals that the app relies on (SPEC section 5)."""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

N_ENVS = 50
STEPS = 100
SEED = 123


def make(**kw):
    return gym.make("LunarLander-v3", continuous=False, **kw)


def main() -> None:
    envs = [make() for _ in range(N_ENVS)]
    rng = np.random.default_rng(0)
    obs = [e.reset(seed=SEED)[0] for e in envs]
    terrains = [[tuple(p[0]) + tuple(p[1]) for p in e.unwrapped.sky_polys] for e in envs]
    same = all(t == terrains[0] for t in terrains)
    print(f"terrain identical across {N_ENVS} envs with same seed: {same}")
    assert same
    print("obs identical at reset:", all(np.allclose(o, obs[0]) for o in obs))

    t0 = time.perf_counter()
    n = 0
    for _ in range(STEPS):
        for e in envs:
            e.step(int(rng.integers(0, 4)))
            n += 1
    dt = time.perf_counter() - t0
    print(f"{n} env steps in {dt:.2f}s -> {n / dt:.0f} steps/s (single thread, random actions)")

    for i in range(3):
        u = envs[i].unwrapped
        print(
            f"env {i}: pos=({u.lander.position.x:.3f},{u.lander.position.y:.3f}) angle={u.lander.angle:.3f} "
            f"legs contact={[l.ground_contact for l in u.legs]} helipad=({u.helipad_x1:.3f},{u.helipad_x2:.3f},{u.helipad_y:.3f}) "
            f"sky_polys={len(u.sky_polys)} poly0={u.sky_polys[0]}"
        )

    # changing weather before reset()
    e = envs[0]
    u = e.unwrapped
    u.gravity = -4.0
    u.enable_wind = True
    u.wind_power = 10.0
    u.turbulence_power = 1.0
    e.reset(seed=5)
    print("world gravity after reset:", u.world.gravity, "wind_idx set:", hasattr(u, "wind_idx"))
    assert abs(u.world.gravity[1] + 4.0) < 1e-9
    for _ in range(20):
        e.step(0)
    print("weather change before reset OK")

    # outcome classification probe
    e = envs[1]
    e.reset(seed=7)
    total, steps, info = 0.0, 0, None
    while True:
        o, r, term, trunc, _ = e.step(0)
        total += r
        steps += 1
        if term or trunc:
            u = e.unwrapped
            print(
                f"noop episode: steps={steps} last r={r} term={term} trunc={trunc} game_over={u.game_over} "
                f"awake={u.lander.awake} |x|={abs(o[0]):.2f}"
            )
            break


if __name__ == "__main__":
    main()
