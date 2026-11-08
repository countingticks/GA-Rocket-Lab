"""Regenerates docs/screenshots/*.png by driving the real window (development helper)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ui_harness import make_app, pump  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def snap(win, name):
    win.grab().save(str(OUT / name))
    print("saved", name)


def main() -> None:
    app, win = make_app((1920, 1080))
    win.showNormal()
    win.resize(1920, 1080)
    pump(app, 1.5)
    snap(win, "01_idle.png")
    # training at 16x, then 1x snapshot with rockets in flight
    win.speed_buttons[2].click()
    win.btn_start.click()
    pump(app, 45)
    win.speed_buttons[0].click()
    t = 0
    while t < 120:
        pump(app, 0.05)
        t += 0.05
        s = win.sim.snap
        if s is not None and 170 < s.step < 320 and win.sim.gen > 20:
            break
    snap(win, "02_training_1x.png")
    win.tabs.setCurrentIndex(2)
    pump(app, 0.5)
    snap(win, "03_network_view.png")
    win.btn_pause.click()
    pump(app, 0.5)
    win.panel.fields["mutation.sigma"].set(0.05)
    win.panel._on_edit()
    win.tabs.setCurrentIndex(0)
    pump(app, 0.5)
    snap(win, "04_paused_tweak.png")
    win.btn_pause.click()
    pump(app, 8)
    win.speed_buttons[2].click()
    pump(app, 10)
    win.tabs.setCurrentIndex(0)
    snap(win, "05_tweak_marker.png")
    win.worker.cancel_final()
    win.worker.stop()
    win.worker.wait(30000)
    win.state = "idle"
    win.on_thread_cleanup() if hasattr(win, "on_thread_cleanup") else None
    # champion mode
    win.mode = "train"
    win.btn_champion.click()
    pump(app, 1.0)
    cp = win.champ_panel
    from PySide6.QtCore import Qt
    for i in range(min(2, cp.list.count())):
        cp.list.item(i).setCheckState(Qt.CheckState.Checked)
    win.speed_buttons[2].click()
    win.tabs.setCurrentIndex(2)
    pump(app, 25)
    t = 0
    while t < 30:
        pump(app, 0.05)
        t += 0.05
        s = win.sim.snap
        if s is not None and 60 < s.step < 120:
            break
    snap(win, "06_champion_mode.png")
    cp.wind_check.setChecked(True)
    pump(app, 0.5)
    snap(win, "07_champion_weather_pending.png")
    win.tabs.setCurrentIndex(3)
    pump(app, 0.5)
    snap(win, "08_runs_tab.png")
    win._stop_champion_worker()
    win.mode = "train"
    win.state = "idle"
    win.close()


if __name__ == "__main__":
    main()
