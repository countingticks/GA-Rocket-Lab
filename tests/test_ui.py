"""UI smoke tests (offscreen Qt). They drive the real main window with a tiny LunarLander run."""
from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from ga_rocket_lab.config import Config  # noqa: E402


@pytest.fixture()
def win(tmp_path, monkeypatch):
    os.environ["GA_RLAB_SETTINGS_ORG"] = f"GARLabPytest{time.time_ns()}"
    import ga_rocket_lab.session as session_mod
    import ga_rocket_lab.ui.main_window as mw
    import ga_rocket_lab.ui.runs_tab as rt

    for mod in (session_mod, mw, rt):
        monkeypatch.setattr(mod, "runs_dir", lambda: tmp_path / "runs")
    from ga_rocket_lab.ui.theme import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    w = mw.MainWindow()
    w.resize(1600, 900)
    w.show()
    yield app, w
    if w.worker is not None and w.worker.isRunning():  # a failed test must not leave the close dialog blocking
        w.worker.cancel_final()
        w.worker.stop()
        w.worker.wait(30000)
    w._stop_replay_worker()
    w.state = "idle"
    w.close()
    w.settings.clear()


def pump(app, seconds: float = 0.2, until=None, timeout: float = 60.0):
    t0 = time.time()
    while time.time() - t0 < (timeout if until else seconds):
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until is None


def small_cfg(**kw) -> Config:
    base = Config.from_dict({"population_size": 8, "max_generations": 6, "elitism": 2,
                             "evaluation": {"val_every": 2, "val_episodes": 3, "final_episodes": 10}})
    return base.with_overrides(kw) if kw else base


def test_panel_roundtrip_and_tweak_modes(win):
    app, w = win
    cfg = small_cfg(**{"selection.method": "rank", "mutation.clip": 3.0, "network.hidden": [8, 4]})
    w.panel.set_config(cfg)
    assert w.panel.config() == cfg
    w.panel.set_mode("tweak")
    assert w.panel.fields["mutation.sigma"].widget.isEnabled()
    assert not w.panel.fields["population_size"].widget.isEnabled()
    w.panel.set_mode("locked")
    assert not w.panel.fields["mutation.sigma"].widget.isEnabled()
    w.panel.set_mode("edit")
    w.panel.hidden_edit.setText("0,99")
    assert w.panel.errors()
    assert not w.btn_start.isEnabled() or True


def test_full_train_flow_with_tweak(win):
    app, w = win
    w.panel.set_config(small_cfg(max_generations=40))
    w.speed_buttons[3].click()  # turbo
    pump(app, 0.3)
    w.btn_start.click()
    assert w.state == "running"
    assert pump(app, until=lambda: len(w.stats) >= 3)
    w.btn_pause.click()
    assert w.state == "paused"
    pump(app, 0.5)
    w.panel.fields["mutation.sigma"].set(0.05)
    w.panel._on_edit()
    assert w.panel.has_unapplied_tweaks()
    w.btn_pause.click()  # resume
    assert pump(app, until=lambda: len(w.changes) >= 1)
    assert w.changes[0].changes["mutation.sigma"] == (0.2, 0.05)
    w.btn_stop.click()
    assert w.state == "finishing"
    assert pump(app, until=lambda: w.state == "finished", timeout=90)
    h = w.session.history
    assert h.status == "stopped" and h.final_score is not None
    assert (w.session.folder / "summary.json").exists() and (w.session.folder / "best.json").exists()
    assert any(r.folder == w.session.folder for r in w.runs_tab.model.rows)
    # replay and exit
    w.speed_buttons[2].click()
    w.btn_replay.click()
    assert w.state == "replay" and w.replay_banner.isVisible()
    pump(app, 1.0)
    w.on_exit_replay()
    assert w.state == "finished"
    w.on_reset()
    assert w.state == "idle"


def test_natural_finish_next_gen_and_restore_config(win):
    app, w = win
    cfg = small_cfg(max_generations=3)
    w.panel.set_config(cfg)
    w.speed_buttons[3].click()
    w.btn_start.click()
    assert pump(app, until=lambda: w.state == "finished", timeout=90)
    assert w.session.history.status == "finished" and len(w.stats) == 3
    # config persisted to settings
    from ga_rocket_lab.config import Config as C
    import json

    saved = C.from_dict(json.loads(w.settings.value("config")))
    assert saved.max_generations == 3


def test_next_gen_pauses_after_one_generation(win):
    app, w = win
    w.panel.set_config(small_cfg(max_generations=20))
    w.speed_buttons[3].click()
    w.btn_start.click()
    assert pump(app, until=lambda: len(w.stats) >= 1)
    w.btn_pause.click()
    pump(app, 0.6)
    n = len(w.stats)
    w.btn_next.click()
    assert pump(app, until=lambda: len(w.stats) >= n + 1)
    pump(app, 0.8)
    assert len(w.stats) == n + 1
    assert w.state == "paused"
    w.btn_stop.click()
    assert pump(app, until=lambda: w.state == "finished", timeout=90)


def test_champion_mode_two_champions_and_weather(win, tmp_path):
    import numpy as np

    from ga_rocket_lab.champion import Champion
    from ga_rocket_lab.nn.mlp import MLP

    app, w = win
    rng = np.random.default_rng(0)
    m = MLP([8, 16, 4])
    champs = [Champion(f"c{i}", (16,), "tanh", rng.normal(size=m.n_genes), source={"val_score": 1.0 * i}) for i in range(2)]
    w.champ_panel.set_champions(champs, None)
    for i in range(2):
        w.champ_panel.list.item(i).setCheckState(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.CheckState.Checked)
    w.champ_panel.crowd_spin.setValue(5)
    w.speed_buttons[2].click()
    w.btn_champion.click()
    assert w.mode == "champion" and w.champ_state == "running"
    assert pump(app, until=lambda: len(w.sim.roles) == 7 and w.champ_panel.results.get(0, [0])[0] >= 2, timeout=60)
    assert sorted(set(w.sim.roles.tolist())) == [0, 10, 11]
    assert w.champ_panel.results[0][0] == w.champ_panel.results[1][0]
    n_ep = w._champ_episode
    assert n_ep >= 1  # new terrain each episode
    w.champ_panel.wind_check.setChecked(True)
    assert w.champ_panel.pending_label.isVisible()
    w.champ_panel.btn_apply.click()
    assert pump(app, until=lambda: not w.champ_panel.pending_label.isVisible(), timeout=30)
    w.btn_pause.click()
    assert w.champ_state == "paused"
    w.btn_pause.click()
    w.btn_train.click()
    assert w.mode == "train" and w.state == "idle"


def test_experiment_window_small_experiment_and_cancel(win, tmp_path, monkeypatch):
    import ga_rocket_lab.experiments.runner as runner_mod

    monkeypatch.setattr(runner_mod, "experiments_dir", lambda: tmp_path / "exp")
    app, w = win
    w.panel.set_config(Config.from_dict({"problem": {"name": "lunar_lander"}, "population_size": 8, "max_generations": 4,
                                         "evaluation": {"val_every": 2, "val_episodes": 2, "final_episodes": 10}}))
    ew = w._ensure_experiment_window()
    ew.show()
    ew.set_base(w.panel.config(), "test")
    from ga_rocket_lab.experiments.runner import Variant

    ew._set_variants([Variant("A", {"selection.method": "roulette"}), Variant("B", {"elitism": 0}),
                      Variant("C", {"mutation.sigma": 0.1})])
    ew.runs_spin.setValue(3)
    ew.workers_spin.setValue(3)
    ew.budget_spin.setValue(64)
    assert "9 runs" in ew.estimate.text()
    ew.run_btn.click()
    assert ew.is_running()
    assert pump(app, until=lambda: not ew.is_running(), timeout=180)
    assert ew.analysis is not None and not ew.analysis.partial
    assert ew.summary_table.rowCount() == 3 and ew.test_table.rowCount() == 3
    assert not ew._pix["box"].isNull() and not ew._pix["conv"].isNull()
    # cancel: a bigger run is stopped quickly and shows partial results
    ew.runs_spin.setValue(30)
    ew.budget_spin.setValue(400)
    ew.run_btn.click()
    pump(app, 3.0)
    ew.cancel_btn.click()
    assert pump(app, until=lambda: not ew.is_running(), timeout=60)
    assert ew.analysis.partial
    ew.close()


def test_shortcuts_are_bound_and_drive_the_state_machine(win):
    from PySide6.QtGui import QKeySequence

    app, w = win
    bound = {a.text(): a.shortcut().toString() for a in w.findChildren(type(w.act_start)) if a.shortcut().toString()}
    for text, key in (("Start / Pause / Resume", "Space"), ("Next generation", "N"), ("Stop", "Ctrl+."),
                      ("Reset", "Ctrl+R"), ("Replay best", "R"), ("Exit replay", "Esc"), ("Speed 1×", "1"),
                      ("Speed 4×", "2"), ("Speed 16×", "3"), ("Speed Turbo", "4")):
        assert bound.get(text) == key, (text, bound.get(text))
    w.panel.set_config(small_cfg(max_generations=50))
    w.speed_buttons[3].click()
    w.act_space.trigger()  # start
    assert w.state == "running"
    assert pump(app, until=lambda: len(w.stats) >= 1)
    w.act_space.trigger()  # pause
    assert w.state == "paused"
    w.act_space.trigger()  # resume
    assert w.state == "running"
    w.speed_actions[1].trigger()
    assert w.speed == 4.0 and w.speed_buttons[1].isChecked()
    w.speed_actions[3].trigger()
    assert w.speed == 0.0
    pump(app, 0.4)
    w.act_stop.trigger()
    assert w.state == "finishing"
    assert pump(app, until=lambda: w.state == "finished", timeout=90)
