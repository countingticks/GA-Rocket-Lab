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
    assert not w.panel.fields["mutation.sigma"].widget.isReadOnly()
    assert w.panel.fields["population_size"].widget.isReadOnly()  # not tweakable
    w.panel.set_mode("locked")
    assert w.panel.fields["mutation.sigma"].widget.isReadOnly()
    w.panel.set_mode("edit")
    w.panel.hidden_edit.setText("0,99")
    assert w.panel.errors()
    assert not w.btn_primary.isEnabled()  # Start is disabled while the settings are invalid
    assert "hidden layers" in w.btn_primary.toolTip().lower()


def test_full_train_flow_with_tweak(win):
    app, w = win
    w.panel.set_config(small_cfg(max_generations=40))
    w.speed_buttons[3].click()  # turbo
    pump(app, 0.3)
    w.btn_primary.click()  # Start
    assert w.state == "running"
    assert pump(app, until=lambda: len(w.stats) >= 3)
    w.btn_primary.click()  # Pause
    assert w.state == "paused"
    pump(app, 0.5)
    w.panel.fields["mutation.sigma"].set(0.05)
    w.panel._on_edit()
    assert w.panel.has_unapplied_tweaks()
    w.btn_primary.click()  # Resume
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
    w.on_replay_last()
    assert w.state == "replay" and w.scene.pill.isVisible()
    pump(app, 1.0)
    w.on_exit_replay()
    assert w.state == "finished"
    assert w.scene.result.isVisible()  # the finished card is back
    w.btn_primary.click()  # New run
    assert w.state == "idle"


def test_natural_finish_next_gen_and_restore_config(win):
    app, w = win
    cfg = small_cfg(max_generations=3)
    w.panel.set_config(cfg)
    w.speed_buttons[3].click()
    w.btn_primary.click()
    assert pump(app, until=lambda: w.state == "finished", timeout=90)
    assert w.session.history.status == "finished" and len(w.stats) == 3
    # config persisted to settings
    from ga_rocket_lab.config import Config as C
    import json

    saved = C.from_dict(json.loads(w.settings.value("config")))
    assert saved.max_generations == 3


def test_next_gen_pauses_after_one_generation(win):
    app, w = win
    # Turbo + tiny population finishes a short run in well under a second, so use a long one: the Pause must land
    # while the run is still going (otherwise the run ends first and Next has nothing to do).
    w.panel.set_config(small_cfg(max_generations=100000))
    w.speed_buttons[3].click()
    w.btn_primary.click()
    assert pump(app, until=lambda: len(w.stats) >= 1)
    w.btn_primary.click()  # Pause
    assert w.state == "paused"
    pump(app, 0.6)
    assert w.state == "paused" and w.worker.is_paused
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
        w.champ_panel.rows[i].check.setChecked(True)
    w.champ_panel.crowd_n = 5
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
    w.btn_champ_primary.click()  # Pause
    assert w.champ_state == "paused" and w.btn_champ_primary.text() == "Resume"
    w.btn_champ_primary.click()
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
    assert ew.box_widget.names == ["A", "B", "C"] and not ew._pix["conv"].isNull()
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
                      ("Reset", "Ctrl+R"), ("Replay best", "R"), ("Settings", "Ctrl+,"), ("Speed 1×", "1"),
                      ("Speed 4×", "2"), ("Speed 16×", "3"), ("Speed Turbo", "4")):
        assert bound.get(text) == key, (text, bound.get(text))
    assert w.esc.key().toString() == "Esc"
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


# ================================================================ redesign (UI_SPEC §10.5)
def test_drawer_is_open_in_idle_and_closes_on_start(win):
    app, w = win
    assert w.drawer.is_open  # open by default in Idle
    w.panel.set_config(small_cfg(max_generations=30))
    w.speed_buttons[3].click()
    w.btn_primary.click()
    assert w.state == "running"
    assert not w.drawer.is_open
    w.toggle_settings()  # it can be opened in any state
    assert w.drawer.is_open
    w.on_escape()  # Esc closes the drawer first
    assert not w.drawer.is_open
    w.worker.cancel_final()
    w.btn_stop.click()
    assert pump(app, until=lambda: w.state == "finished", timeout=90)


def test_locked_fields_are_read_only_but_not_disabled(win):
    app, w = win
    w.panel.set_mode("locked")
    for key, f in w.panel.fields.items():
        assert f.widget.isEnabled(), key
        target = f.target
        if hasattr(target, "isReadOnly"):
            assert target.isReadOnly(), key
        else:
            assert target.locked, key
    w.panel.set_mode("edit")
    assert not w.panel.fields["population_size"].widget.isReadOnly()


def test_clicking_the_progress_chart_while_paused_replays_that_generation(win):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    app, w = win
    w.panel.set_config(small_cfg(max_generations=40))
    w.speed_buttons[3].click()
    w.btn_primary.click()
    assert pump(app, until=lambda: len(w.stats) >= 4)
    assert not w.fitness.clickable  # running: the chart does nothing
    w.btn_primary.click()  # pause
    assert w.state == "paused" and w.fitness.clickable and w.hint.isVisibleTo(w)
    pump(app, 0.5)
    w.speed_buttons[2].click()
    fit = w.fitness
    vb = fit.plot.getPlotItem().vb
    pos = fit.plot.mapFromScene(vb.mapViewToScene(QPointF(2.0, 0.0)))
    QTest.mouseClick(fit.plot.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert pump(app, until=lambda: w.state == "replay", timeout=10)
    assert w._replay_gen == 2 and w.scene.pill.isVisible()
    assert "generation 2" in w.scene.pill_text.text()
    w.on_escape()
    assert w.state == "paused"
    w.worker.cancel_final()
    w.btn_stop.click()
    assert pump(app, until=lambda: w.state == "finished", timeout=90)


def test_interrupted_runs_are_detected_on_startup(tmp_path, monkeypatch):
    import json

    import ga_rocket_lab.ui.runs_tab as rt

    root = tmp_path / "runs"
    for name, status in (("20260101-100000_dead", "running"), ("20260101-110000_ok", "finished")):
        d = root / name
        d.mkdir(parents=True)
        Config().save(d / "config.json")
        (d / "summary.json").write_text(json.dumps({"name": name, "status": status, "generations": 3}), encoding="utf-8")
    monkeypatch.setattr(rt, "runs_dir", lambda: root)
    app = QApplication.instance() or QApplication([])
    from ga_rocket_lab.ui.theme import apply_theme

    apply_theme(app)
    page = rt.RunsPage()
    by = {r.name: r for r in page.model.rows}
    assert by["20260101-100000_dead"].status == "interrupted" and by["20260101-100000_dead"].result == "Interrupted"
    assert by["20260101-110000_ok"].status == "finished"
    # a live run of this app is not an interrupted one
    live = rt.row_from_folder(root / "20260101-100000_dead", {root / "20260101-100000_dead"})
    assert live.status == "running"


def test_progress_y_range_is_not_driven_by_worst(win):
    from ga_rocket_lab.ga.history import GenerationStats

    app, w = win

    def st(g, best, mean, worst):
        return GenerationStats(g, best, mean, mean, worst, 1.0, best, float("nan"), 1.0, 1.0, 100 * g, 0, 0, 0, 0, 0, 0.2, 1.0)

    w.fitness.set_stats([st(g, 100 + g, 20.0, -5000.0) for g in range(10)])
    lo, hi = w.fitness.y_range
    assert lo == -300.0 and -400 < hi < 400  # worst (-5000) is ignored
    w.fitness.set_stats([st(g, 900.0, 20.0, -5000.0) for g in range(10)])
    assert w.fitness.y_range[1] > 900.0  # but a very high best does widen it
    w.fitness.set_stats([])
    assert w.fitness.y_range == (-300.0, 330.0)


def test_no_icons_anywhere(win):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QAbstractButton

    app, w = win
    ew = w._ensure_experiment_window()
    ew.show()
    for root in (w, ew):
        for b in root.findChildren(QAbstractButton):
            assert b.icon().isNull(), (root.windowTitle(), b.text())
        for a in root.findChildren(QAction):
            assert a.icon().isNull(), a.text()
    ew.close()


def test_toast_and_escape_priorities(win):
    app, w = win
    w.toast("Saved as champion")
    assert w.toasts.visible_text() == "Saved as champion"
    w.toast("Something broke", error=True)
    assert w.toasts.lab.property("error") == "true"
    w.toasts.timer.setInterval(50)  # shorten the 4 s for the test
    w.toasts.timer.start()
    assert pump(app, until=lambda: w.toasts.visible_text() == "", timeout=5)
    assert w.drawer.is_open
    w.on_escape()
    assert not w.drawer.is_open


def test_champion_landed_counters_increment_and_reset(win):
    import numpy as np

    from ga_rocket_lab.champion import Champion
    from ga_rocket_lab.nn.mlp import MLP

    app, w = win
    m = MLP([8, 16, 4])
    rng = np.random.default_rng(1)
    champs = [Champion(f"c{i}", (16,), "tanh", rng.normal(size=m.n_genes)) for i in range(2)]
    cp = w.champ_panel
    cp.set_champions(champs, None)
    for r in cp.rows:
        r.check.setChecked(True)
    cp.add_results([(True, 250.0), (False, -100.0)])
    cp.add_results([(True, 240.0), (True, 10.0)])
    assert cp.rows[0].count.text().startswith("2")
    assert cp.rows[1].count.text().startswith("1")
    assert cp.result_rows()[1][2:4] == (2, 1)
    cp.mark_weather_applied(True)  # a weather change starts a fresh tally
    assert cp.rows[0].count.text().count("—") == 1


def test_toggle_whole_shape_is_clickable(win):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    app, w = win
    for chk in (w.champ_panel.wind_check, w.panel.adv_check):
        chk.show()
        before = chk.isChecked()
        for x in (2, chk.width() - 3):  # both extreme edges
            QTest.mouseClick(chk, Qt.MouseButton.LeftButton, pos=QPoint(x, chk.height() // 2))
        assert chk.isChecked() == before  # two clicks -> back where it started, so both registered
        QTest.mouseClick(chk, Qt.MouseButton.LeftButton, pos=QPoint(chk.width() - 3, chk.height() // 2))
        assert chk.isChecked() != before
