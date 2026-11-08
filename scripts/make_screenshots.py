"""Regenerates docs/screenshots/*.png by driving the real window (development helper).

    uv run python scripts/make_screenshots.py [--out DIR] [--size 1920x1080]

Takes about five minutes: it trains a short demo run (16x), taps the UI through every state of the redesign
(docs/ui-redesign/UI_SPEC.md §10) and runs a small experiment for the last screenshot (written to a temp folder).
Each file shows what its name says.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ui_harness import make_app, pump  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    ap.add_argument("--size", default="1920x1080")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(x) for x in args.size.split("x"))

    def snap(widget, name):
        widget.grab().save(str(out / name))
        print("saved", name, flush=True)

    def wait(app, cond, timeout=240.0):
        t0 = time.time()
        while time.time() - t0 < timeout and not cond():
            pump(app, 0.05)
        return cond()

    app, win = make_app((w, h))
    win.showNormal()
    win.resize(w, h)
    pump(app, 1.5)

    # 01 — Idle, Settings drawer open (the default in Idle)
    snap(win, "01_idle_settings.png")

    # a short demo run: demo_fast preset, 150 generations, 16x
    win.load_preset(str(ROOT / "presets" / "demo_fast.json"))
    win.panel.fields["max_generations"].set(150)
    win.panel._on_edit()
    win.drawer.set_open_immediately(False)
    win.speed_buttons[2].click()
    win.btn_primary.click()
    wait(app, lambda: len(win.stats) >= 8)

    # a first applied change (shows the dashed marker on the chart): sigma 0.15 -> 0.10 at the next generation
    win.btn_primary.click()  # pause
    pump(app, 0.4)
    win.panel.fields["mutation.sigma"].set(0.10)
    win.panel._on_edit()
    win.btn_primary.click()  # resume: applies it
    wait(app, lambda: len(win.changes) >= 1 and len(win.stats) >= 22)

    # 02 — Running at 1x with rockets in flight
    win.speed_buttons[0].click()
    t0 = time.time()
    while time.time() - t0 < 120:
        pump(app, 0.05)
        s = win.sim.snap
        if s is not None and 45 < s.step < 130:
            break
    snap(win, "02_running.png")

    # 03 — Paused with pending changes, Settings drawer open
    win.speed_buttons[2].click()
    win.btn_primary.click()  # pause
    pump(app, 0.8)
    win.panel.fields["mutation.sigma"].set(0.05)
    win.panel.fields["elitism"].set(5)
    win.panel._on_edit()
    win.drawer.set_open_immediately(True)
    pump(app, 0.6)
    snap(win, "03_paused_changes.png")
    win.drawer.set_open_immediately(False)

    # 04 — Turbo (the last frame stays under the veil)
    win.speed_buttons[3].click()
    win.btn_primary.click()  # resume
    pump(app, 4.0)
    snap(win, "04_turbo.png")

    # 05 — Finished, result card
    wait(app, lambda: win.state == "finished", timeout=420)
    pump(app, 1.0)
    snap(win, "05_finished.png")

    # 06 — Replay of a generation (click on the chart)
    win.speed_buttons[0].click()
    gen = max(0, len(win.stats) - 12)
    win.fitness.click_generation(gen)
    t0 = time.time()
    while time.time() - t0 < 60:
        pump(app, 0.05)
        s = win.sim.snap
        if win.state == "replay" and s is not None and 90 < s.step < 220:
            break
    snap(win, "06_replay.png")

    # 07 — Network tab (live activations of the replayed individual)
    win.chart_pills.buttons[2].click()
    win._on_chart_tab(2)
    pump(app, 0.4)
    snap(win, "07_network.png")
    win.chart_pills.buttons[0].click()
    win._on_chart_tab(0)
    win.on_exit_replay()

    # 08 — Champion mode: three champions on a windy terrain with the new weather pending
    win.btn_champion.click()
    win._on_mode(1)
    cp = win.champ_panel
    for r in cp.rows[:3]:
        r.check.setChecked(True)
    win.speed_buttons[2].click()
    pump(app, 22)
    # the new weather stays pending (it would reset the landed counters when the next landing starts)
    t0 = time.time()
    while time.time() - t0 < 60:
        pump(app, 0.05)
        s = win.sim.snap
        if s is not None and 70 < s.step < 160:
            break
    cp.wind_check.setChecked(True)
    cp.wind_power.setValue(18.0)
    pump(app, 0.3)
    snap(win, "08_champion.png")
    win._on_mode(0)
    win.mode_pills.set_index(0)

    # 09 — Runs page with two runs compared
    win._on_mode(2)
    win.mode_pills.set_index(2)
    rp = win.runs_tab
    for i, r in enumerate(rp.model.rows):
        if r.folder is not None and r.solved and sum(x.checked for x in rp.model.rows) < 2:
            rp.set_checked(i, True)
    rp.select_first()
    pump(app, 0.8)
    snap(win, "09_runs.png")
    win._on_mode(0)
    win.mode_pills.set_index(0)

    # 10 — Experiment window, Results (a small real experiment written to a temp folder)
    import ga_rocket_lab.experiments.runner as runner_mod
    from ga_rocket_lab.config import Config
    from ga_rocket_lab.experiments.runner import Variant

    tmp = Path(tempfile.mkdtemp(prefix="exp_shots_"))
    runner_mod.experiments_dir = lambda: tmp  # keep the screenshot experiment out of experiments_out/
    ew = win._ensure_experiment_window()
    ew.resize(1280, 820)
    ew.show()
    ew.set_base(Config.from_dict({"population_size": 20, "max_generations": 30, "elitism": 2,
                                  "evaluation": {"val_every": 3, "val_episodes": 3, "final_episodes": 20}}), "demo")
    ew.question = "Which selection works best?"
    ew.name_edit.setText("selection_demo")
    ew._set_variants([Variant("Roulette", {"selection.method": "roulette"}), Variant("Rank", {"selection.method": "rank"}),
                      Variant("Tournament 5", {"selection.method": "tournament", "selection.k": 5}),
                      Variant("Truncation", {"selection.method": "truncation"})])
    ew.runs_spin.setValue(6)
    ew.workers_spin.setValue(4)
    ew.budget_spin.setValue(120)
    ew.run_btn.click()
    wait(app, lambda: not ew.is_running(), timeout=900)
    pump(app, 1.5)
    snap(ew, "10_experiment_results.png")

    ew.close()
    win.state = "idle"
    win.close()


if __name__ == "__main__":
    main()
