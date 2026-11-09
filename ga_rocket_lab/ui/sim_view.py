"""SimView: draws the whole population on one terrain with QPainter; SceneCard: the rounded card around it with the
floating result card and replay pill (UI_SPEC §5.1)."""

from __future__ import annotations

import math
import random
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget

from ..problems.lunar_lander import LANDER_POLY, LEG_H
from ..sim.snapshot import CRASHED, FLYING, LANDED, OUT_OF_BOUNDS, TIMEOUT, WORLD_H, WORLD_W, Snapshot, Terrain
from . import theme
from .widgets import button, fade_in, label

ROLE_CROWD, ROLE_ELITE, ROLE_BEST = 0, 1, 2
ROLE_CHAMP0 = 10  # champion k has role ROLE_CHAMP0 + k
FADE_SECONDS = 0.5
CARD_RADIUS = 16

SHOW_ALL, SHOW_ELITES, SHOW_BEST = "all", "elites", "best"


class SimView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(240)
        self.setAutoFillBackground(False)
        self.terrain: Terrain | None = None
        self.snap: Snapshot | None = None
        self.roles: np.ndarray = np.zeros(0, dtype=np.int64)
        self.islands: np.ndarray | None = None  # island model: island index of every drawn individual (None: no tint)
        self.champ_colors: list[str] = list(theme.SERIES)
        self.filter = SHOW_ALL
        self.fade_enabled = True
        self.show_trails = True
        self.crowd_scale = 1.0  # Champion mode draws the crowd at 45% of the Train opacity
        self.gen = 0
        self.max_gen = 0
        self.hud: list[tuple[str, bool]] | None = None  # [(text, is_value)] segments, top-left
        self.veil: tuple[str, str] | None = None  # (title, sub) shown over a dimmed last frame
        self._end_time: dict[int, float] = {}
        self._trail: deque[tuple[float, float]] = deque(maxlen=400)
        self._trail_index = -1
        self._dirty = True
        self._jitter = [random.random() for _ in range(512)]
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)

    # ---- state -----------------------------------------------------------------------------------
    def clear(self) -> None:
        self.snap = None
        self.terrain = None
        self._end_time.clear()
        self._trail.clear()
        self._dirty = True

    def set_roles(self, roles: np.ndarray) -> None:
        self.roles = np.asarray(roles, dtype=np.int64)
        self.islands = None
        self._trail_index = int(np.argmax(self.roles == ROLE_BEST)) if (self.roles == ROLE_BEST).any() else -1
        self._trail.clear()
        self._dirty = True

    def set_islands(self, ids: np.ndarray | None) -> None:
        """Tint the crowd and the elites per island (call after set_roles; only meaningful with 2+ islands)."""
        self.islands = None if ids is None else np.asarray(ids, dtype=np.int64)

    def set_filter(self, f: str) -> None:
        self.filter = f
        self._dirty = True

    def set_hud(self, parts: list[tuple[str, bool]] | None) -> None:
        self.hud = parts
        self._dirty = True

    def set_veil(self, title: str | None, sub: str = "") -> None:
        self.veil = (title, sub) if title else None
        self._dirty = True

    def set_snapshot(self, snap: Snapshot) -> None:
        prev = self.snap
        if snap.terrain is not None:
            self.terrain = snap.terrain
        new_episode = prev is None or snap.step <= prev.step or snap.terrain is not None and snap.step <= 1
        if new_episode:
            self._end_time.clear()
            self._trail.clear()
        now = time.perf_counter()
        ended = np.flatnonzero((snap.state == CRASHED) | (snap.state == OUT_OF_BOUNDS))
        for i in ended:
            self._end_time.setdefault(int(i), now)
        if 0 <= self._trail_index < len(snap.pos):
            self._trail.append((float(snap.pos[self._trail_index, 0]), float(snap.pos[self._trail_index, 1])))
        self.snap = snap
        self._dirty = True

    def request_repaint(self) -> None:
        self._dirty = True

    def _tick(self) -> None:
        if self._dirty or (self.fade_enabled and self._end_time):
            self._dirty = False
            self.update()

    # ---- geometry --------------------------------------------------------------------------------
    def _transform(self) -> tuple[float, float, float]:
        """Uniform scale that fits the world, anchored to the bottom; extra space becomes sky."""
        w, h = self.width(), self.height()
        s = min(w / (WORLD_W + 1.6), h / (WORLD_H + 1.07))
        ox = (w - WORLD_W * s) / 2
        oy = h - 0.47 * s  # y of world y=0
        return s, ox, oy

    # ---- painting --------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), CARD_RADIUS, CARD_RADIUS)
        p.setClipPath(clip)
        p.fillRect(self.rect(), theme.qc(theme.SCENE))
        s, ox, oy = self._transform()

        def pt(x: float, y: float) -> QPointF:
            return QPointF(ox + x * s, oy - y * s)

        if self.terrain is not None:
            t = self.terrain
            pts = list(t.points)
            xl, xr = -ox / s - 1.0, (w - ox) / s + 1.0
            line = [(xl, pts[0][1])] + [(x, y) for x, y in pts] + [(xr, pts[-1][1])]
            poly = QPolygonF([pt(x, y) for x, y in line] + [pt(xr, -2.0), pt(xl, -2.0)])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qc(theme.GROUND))
            p.drawPolygon(poly)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(theme.qc(theme.GROUND_EDGE), 1))
            p.drawPolyline(QPolygonF([pt(x, y) for x, y in line]))
            p.setPen(QPen(theme.qc(theme.INK), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(pt(t.helipad_x1, t.helipad_y), pt(t.helipad_x2, t.helipad_y))
            for x in (t.helipad_x1, t.helipad_x2):
                p.setPen(QPen(theme.qc(theme.INK_3), 1))
                p.drawLine(pt(x, t.helipad_y), pt(x, t.helipad_y + 0.7))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(theme.qc(theme.INK_2))
                p.drawPolygon(QPolygonF([pt(x, t.helipad_y + 0.7), pt(x + 0.4, t.helipad_y + 0.57), pt(x, t.helipad_y + 0.44)]))

        snap = self.snap
        if snap is not None:
            n = len(snap.pos)
            roles = self.roles if len(self.roles) == n else np.zeros(n, dtype=np.int64)
            if self.show_trails and len(self._trail) > 1 and self._trail_index >= 0 and (roles == ROLE_BEST).sum() == 1 and n == 1:
                p.setBrush(Qt.BrushStyle.NoBrush)
                pen = QPen(theme.qc(theme.FLARE, 0.35), 1.2, Qt.PenStyle.CustomDashLine)
                pen.setDashPattern([3, 3])
                p.setPen(pen)
                p.drawPolyline(QPolygonF([pt(x, y) for x, y in self._trail]))
            order = np.argsort(roles, kind="stable")
            isl_ok = self.islands is not None and len(self.islands) == n
            now = time.perf_counter()
            for i in order:
                role = int(roles[i])
                if self.filter == SHOW_ELITES and role == ROLE_CROWD:
                    continue
                if self.filter == SHOW_BEST and role != ROLE_BEST and role < ROLE_CHAMP0:
                    continue
                alpha = 1.0
                state = int(snap.state[i])
                if state in (CRASHED, OUT_OF_BOUNDS) and self.fade_enabled and role < ROLE_CHAMP0 and role != ROLE_BEST:
                    alpha = 1.0 - (now - self._end_time.get(int(i), now)) / FADE_SECONDS
                    if alpha <= 0:
                        continue
                if role == ROLE_CROWD:
                    alpha *= self.crowd_scale
                self._draw_rocket(p, snap, int(i), role, state, alpha, pt, island=int(self.islands[i]) if isl_ok else -1)

        self._draw_overlay(p)
        p.end()

    def _colors(self, role: int, state: int, island: int = -1) -> tuple[QColor, QColor, float]:
        """(stroke, fill, stroke width) for a rocket."""
        if state == LANDED:
            return theme.qc(theme.GOOD), theme.qc(theme.GOOD, 0.14), 1.8
        if state in (CRASHED, OUT_OF_BOUNDS):
            return theme.qc(theme.BAD, 0.5), QColor(0, 0, 0, 0), 1.3
        if state == TIMEOUT:
            return theme.qc(theme.INK, 0.12), theme.qc(theme.INK, 0.04), 1.2
        if role == ROLE_BEST:
            return theme.qc(theme.FLARE), theme.qc(theme.FLARE, 0.30), 2.0
        if role >= ROLE_CHAMP0:
            c = self.champ_colors[(role - ROLE_CHAMP0) % len(self.champ_colors)]
            return theme.qc(c), theme.qc(c, 0.28), 2.0
        if island >= 0:  # island model: a muted per-island hue instead of neutral white
            c = theme.ISLANDS[island % len(theme.ISLANDS)]
            if role == ROLE_ELITE:
                return theme.qc(c, 0.9), theme.qc(c, 0.2), 1.5
            return theme.qc(c, 0.5), theme.qc(c, 0.1), 1.0
        if role == ROLE_ELITE:
            return theme.qc(theme.INK, 0.75), theme.qc(theme.INK, 0.16), 1.5
        return theme.qc(theme.INK, 0.26), theme.qc(theme.INK, 0.07), 1.0

    def _draw_rocket(self, p: QPainter, snap: Snapshot, i: int, role: int, state: int, alpha: float, pt,
                     island: int = -1) -> None:
        x, y, a = snap.pos[i]
        ca, sa = math.cos(a), math.sin(a)

        def tr(lx: float, ly: float) -> QPointF:
            return pt(x + lx * ca - ly * sa, y + lx * sa + ly * ca)

        stroke, fill, width = self._colors(role, state, island)
        stroke.setAlphaF(stroke.alphaF() * alpha)
        fill.setAlphaF(fill.alphaF() * alpha)
        # engine flame: FLARE, 90% (45% on crowd landers), +-20% length jitter
        act = int(snap.action[i])
        if state == FLYING and act in (1, 2, 3):
            j = self._jitter[(i * 7 + snap.step) % len(self._jitter)]
            f = 1.0 + (j - 0.5) * 0.4
            if act == 2:
                tri = QPolygonF([tr(-0.18, -0.33), tr(0.18, -0.33), tr(0, -0.33 - 0.55 * f)])
            else:
                d = -1.0 if act == 1 else 1.0
                tri = QPolygonF([tr(d * 0.57, 0.1), tr(d * 0.57, -0.1), tr(d * (0.57 + 0.3 * f), 0.0)])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qc(theme.FLARE, (0.45 if role == ROLE_CROWD else 0.9) * alpha))
            p.drawPolygon(tri)
        # legs: lines along the physical leg boxes
        p.setPen(QPen(stroke, max(1.0, width * 0.9), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for j in range(2):
            lx, ly, la, _contact = snap.legs[i, j]
            c, s_ = math.cos(la), math.sin(la)
            p.drawLine(pt(lx + LEG_H * s_, ly - LEG_H * c), pt(lx - LEG_H * s_, ly + LEG_H * c))
        p.setPen(QPen(stroke, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(fill)
        p.drawPolygon(QPolygonF([tr(float(px), float(py)) for px, py in LANDER_POLY]))

    def _draw_overlay(self, p: QPainter) -> None:
        if self.hud:
            f = theme.mono(13)
            p.setFont(f)
            fm = p.fontMetrics()
            x = 20.0
            base = 16 + fm.ascent()
            for text, is_value in self.hud:
                p.setPen(theme.qc(theme.INK if is_value else theme.INK_3))
                p.drawText(QPointF(x, base), text)
                x += fm.horizontalAdvance(text)

        if self.veil:
            p.fillRect(self.rect(), theme.qc(theme.SCENE, 0.78))
            title, sub = self.veil
            cx, cy = self.width() / 2, self.height() / 2
            p.setFont(theme.sans(16, 500))
            p.setPen(theme.qc(theme.INK))
            p.drawText(QRectF(0, cy - 30, self.width(), 24), Qt.AlignmentFlag.AlignCenter, title)
            if sub:
                p.setFont(theme.sans(13))
                p.setPen(theme.qc(theme.INK_3))
                p.drawText(QRectF(0, cy - 2, self.width(), 22), Qt.AlignmentFlag.AlignCenter, sub)


class SceneCard(QWidget):
    """The scene with the floating result card and replay pill on top."""

    save_champion = Signal()
    new_run = Signal()
    replay_again = Signal()
    replay_done = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.sim = SimView(self)
        self.setMinimumSize(420, 300)

        # run-finished card
        self.result = QFrame(self)
        self.result.setObjectName("ResultCard")
        self.result.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        rl = QHBoxLayout(self.result)
        rl.setContentsMargins(28, 20, 20, 20)
        rl.setSpacing(36)
        c1 = QVBoxLayout()
        c1.setSpacing(2)
        c1.addWidget(label("Final score", "caption"))
        self.res_value = label("", "mono")
        self.res_value.setFont(theme.mono(28, 500))
        c1.addWidget(self.res_value)
        rl.addLayout(c1)
        c2 = QVBoxLayout()
        c2.setSpacing(2)
        c2.addWidget(label("Result", "caption"))
        self.res_text = label("", "title")
        c2.addWidget(self.res_text)
        self.res_sub = label("", "hint")
        c2.addWidget(self.res_sub)
        rl.addLayout(c2)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_save = button("Save as champion")
        self.btn_new = button("New run", "primary")
        row.addWidget(self.btn_save)
        row.addWidget(self.btn_new)
        rl.addLayout(row)
        self.result.hide()
        self.btn_save.clicked.connect(self.save_champion.emit)
        self.btn_new.clicked.connect(self.new_run.emit)

        # replay pill
        self.pill = QFrame(self)
        self.pill.setObjectName("Float")
        self.pill.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        pl = QHBoxLayout(self.pill)
        pl.setContentsMargins(20, 6, 6, 6)
        pl.setSpacing(14)
        self.pill_text = label("", "body")
        pl.addWidget(self.pill_text)
        self.btn_again = button("Replay again", small=True)
        self.btn_done = button("Done", "primary", small=True, tip="Esc")
        pl.addWidget(self.btn_again)
        pl.addWidget(self.btn_done)
        self.pill.hide()
        self.btn_again.clicked.connect(self.replay_again.emit)
        self.btn_done.clicked.connect(self.replay_done.emit)

    # ---- result card ---------------------------------------------------------------------------------
    def show_result(self, score: float | None, solved: bool | None, text: str, sub: str) -> None:
        self.res_value.setText("—" if score is None else f"{score:.1f}")
        theme.set_variant(self.res_value, "tone", "good" if solved else "")
        self.res_text.setText(text)
        self.res_sub.setText(sub)
        self.result.adjustSize()
        self._layout_overlays()
        if not self.result.isVisible():
            self.result.show()
            fade_in(self.result)
        self.result.raise_()

    def hide_result(self) -> None:
        self.result.hide()

    # ---- replay pill ---------------------------------------------------------------------------------
    def show_replay(self, gen: int, score: float) -> None:
        self.set_replay_text(gen, score)
        self._layout_overlays()
        if not self.pill.isVisible():
            self.pill.show()
            fade_in(self.pill)
        self.pill.raise_()

    def set_replay_text(self, gen: int, score: float) -> None:
        self.pill_text.setText(f"Replaying the best of generation {gen} · score {score:.1f}")
        self.pill.adjustSize()
        self._layout_overlays()

    def hide_replay(self) -> None:
        self.pill.hide()

    def resizeEvent(self, e) -> None:  # noqa: N802
        self.sim.setGeometry(self.rect())
        self._layout_overlays()

    def _layout_overlays(self) -> None:
        r = self.result
        r.adjustSize()
        r.move((self.width() - r.width()) // 2, self.height() - r.height() - 24)
        q = self.pill
        q.adjustSize()
        q.move((self.width() - q.width()) // 2, 16)
