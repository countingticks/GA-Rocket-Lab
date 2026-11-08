"""SimView: draws the whole population on one terrain with QPainter (SPEC 6.6)."""

from __future__ import annotations

import math
import random
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..problems.lunar_lander import LANDER_POLY, LEG_H, LEG_W
from ..sim.snapshot import (CRASHED, FLYING, LANDED, OUT_OF_BOUNDS, TIMEOUT, WORLD_H, WORLD_W, Snapshot, Terrain)
from . import theme

ROLE_CROWD, ROLE_ELITE, ROLE_BEST = 0, 1, 2
ROLE_CHAMP0 = 10  # champion k has role ROLE_CHAMP0 + k
FADE_SECONDS = 0.5

SHOW_ALL, SHOW_ELITES, SHOW_BEST = "all", "elites", "best"


class SimView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(240)
        self.setAutoFillBackground(False)
        self.terrain: Terrain | None = None
        self.snap: Snapshot | None = None
        self.roles: np.ndarray = np.zeros(0, dtype=np.int64)
        self.champ_colors: list[str] = list(theme.SERIES_COLORS)
        self.filter = SHOW_ALL
        self.fade_enabled = True
        self.show_trails = False
        self.speed_text = ""
        self.effective_text = ""
        self.gen = 0
        self.max_gen = 0
        self.max_steps = 1000
        self.show_counts = True
        self.info_text: str | None = None  # replaces the default top-left overlay
        self.banner: str | None = None  # big centred text
        self.banner_dim = False
        self.sub_banner: str | None = None
        self._end_time: dict[int, float] = {}
        self._trail: deque[tuple[float, float]] = deque(maxlen=300)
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
        self._trail_index = int(np.argmax(self.roles == ROLE_BEST)) if (self.roles == ROLE_BEST).any() else -1
        self._trail.clear()
        self._dirty = True

    def set_filter(self, f: str) -> None:
        self.filter = f
        self._dirty = True

    def set_banner(self, text: str | None, dim: bool = False, sub: str | None = None) -> None:
        self.banner, self.banner_dim, self.sub_banner = text, dim, sub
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
        if self._trail_index >= 0 and self._trail_index < len(snap.pos):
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
        w, h = self.width(), self.height()
        total_h = WORLD_H + 1.2  # headroom: landers spawn at the very top of the world
        s = min(w / WORLD_W, h / total_h)
        ox = (w - WORLD_W * s) / 2
        oy = (h + total_h * s) / 2 - 0.1 * s  # y of world y=0
        return s, ox, oy

    # ---- painting --------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.qc(theme.BG))
        s, ox, oy = self._transform()

        def pt(x: float, y: float) -> QPointF:
            return QPointF(ox + x * s, oy - y * s)

        if self.terrain is not None:
            t = self.terrain
            poly = QPolygonF([pt(x, y) for x, y in t.points] + [pt(WORLD_W, 0), pt(0, 0)])
            p.setPen(QPen(theme.qc(theme.TERRAIN_LINE), 2))
            p.setBrush(QBrush(theme.qc(theme.TERRAIN_FILL)))
            p.drawPolygon(poly)
            p.setPen(QPen(theme.qc(theme.TEXT), 3))
            p.drawLine(pt(t.helipad_x1, t.helipad_y), pt(t.helipad_x2, t.helipad_y))
            p.setPen(QPen(theme.qc(theme.WARN), 2))
            for x in (t.helipad_x1, t.helipad_x2):
                p.drawLine(pt(x, t.helipad_y), pt(x, t.helipad_y + 0.9))
                flag = QPolygonF([pt(x, t.helipad_y + 0.9), pt(x, t.helipad_y + 0.6), pt(x + 0.5, t.helipad_y + 0.75)])
                p.setBrush(QBrush(theme.qc(theme.WARN)))
                p.drawPolygon(flag)

        snap = self.snap
        if snap is not None:
            n = len(snap.pos)
            roles = self.roles if len(self.roles) == n else np.zeros(n, dtype=np.int64)
            if self.show_trails and len(self._trail) > 1:
                p.setPen(QPen(theme.qc(theme.ACCENT, 0.5), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF([pt(x, y) for x, y in self._trail]))
            order = np.argsort(roles, kind="stable")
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
                self._draw_rocket(p, snap, int(i), role, state, alpha, pt, s)

        self._draw_overlay(p)
        p.end()

    def _role_color(self, role: int) -> QColor:
        if role == ROLE_BEST:
            return theme.qc(theme.ACCENT)
        if role == ROLE_ELITE:
            return theme.qc(theme.ELITE)
        if role >= ROLE_CHAMP0:
            return theme.qc(self.champ_colors[(role - ROLE_CHAMP0) % len(self.champ_colors)])
        return theme.qc(theme.CROWD, 0.35)

    def _draw_rocket(self, p: QPainter, snap: Snapshot, i: int, role: int, state: int, alpha: float, pt, s: float) -> None:
        x, y, a = snap.pos[i]
        ca, sa = math.cos(a), math.sin(a)

        def tr(lx: float, ly: float) -> QPointF:
            return pt(x + lx * ca - ly * sa, y + lx * sa + ly * ca)

        color = self._role_color(role)
        outline = QColor(color)
        if state in (CRASHED, OUT_OF_BOUNDS):
            color = theme.qc(theme.BAD, 0.9 if role < ROLE_CHAMP0 else 1.0)
            outline = QColor(color)
        elif state == TIMEOUT:
            color = theme.qc("#8A8F98", 0.8)
            outline = QColor(color)
        color = QColor(color)
        color.setAlphaF(color.alphaF() * alpha)
        outline.setAlphaF(max(outline.alphaF(), 0.6) * alpha)
        width = 1.5
        if state == LANDED:
            outline = theme.qc(theme.OK, alpha)
            width = 3.0
        # flame
        act = int(snap.action[i])
        if state == FLYING and act in (1, 2, 3):
            j = self._jitter[(i * 7 + snap.step) % len(self._jitter)]
            f = 1.0 + (j - 0.5) * 0.4
            if act == 2:
                length = 0.55 * f
                tri = QPolygonF([tr(-0.18, -0.33), tr(0.18, -0.33), tr(0, -0.33 - length)])
            else:
                d = -1.0 if act == 1 else 1.0
                tri = QPolygonF([tr(d * 0.57, 0.1), tr(d * 0.57, -0.1), tr(d * (0.57 + 0.3 * f), 0.0)])
            g = QLinearGradient(tr(0, -0.33), tr(0, -0.33 - 0.55))
            g.setColorAt(0, theme.qc(theme.WARN, alpha))
            g.setColorAt(1, theme.qc(theme.ACCENT, alpha * 0.9))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawPolygon(tri)
        p.setPen(QPen(outline, width))
        p.setBrush(QBrush(color))
        p.drawPolygon(QPolygonF([tr(float(px), float(py)) for px, py in LANDER_POLY]))
        # legs
        for j in range(2):
            lx, ly, la, contact = snap.legs[i, j]
            c, s_ = math.cos(la), math.sin(la)
            corners = []
            for dx, dy in ((-LEG_W, -LEG_H), (LEG_W, -LEG_H), (LEG_W, LEG_H), (-LEG_W, LEG_H)):
                corners.append(pt(lx + dx * c - dy * s_, ly + dx * s_ + dy * c))
            p.setPen(QPen(outline, 1))
            p.setBrush(QBrush(theme.qc(theme.OK, alpha) if contact > 0.5 else color))
            p.drawPolygon(QPolygonF(corners))

    def _draw_overlay(self, p: QPainter) -> None:
        mono = QFont("Consolas", 12)
        p.setFont(mono)
        snap = self.snap
        text = self.info_text
        if text is None and snap is not None and self.show_counts:
            st = snap.state
            text = (f"Gen {self.gen}/{self.max_gen}  Step {snap.step}/{self.max_steps}  Flying {int((st == FLYING).sum())}  "
                    f"Landed {int((st == LANDED).sum())}  Crashed {int(((st == CRASHED) | (st == OUT_OF_BOUNDS)).sum())}")
        if text:
            fm = p.fontMetrics()
            r = QRectF(8, 6, fm.horizontalAdvance(text) + 16, fm.height() + 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qc(theme.BG, 0.7))
            p.drawRoundedRect(r, 4, 4)
            p.setPen(theme.qc(theme.TEXT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        if self.speed_text:
            label = self.speed_text + (f"  ({self.effective_text})" if self.effective_text else "")
            fm = p.fontMetrics()
            w = fm.horizontalAdvance(label) + 16
            r = QRectF(self.width() - w - 8, 6, w, fm.height() + 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qc(theme.BG, 0.7))
            p.drawRoundedRect(r, 4, 4)
            p.setPen(theme.qc(theme.ACCENT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
        if self.banner:
            if self.banner_dim:
                p.fillRect(self.rect(), theme.qc("#000000", 0.5))
            big = QFont("Segoe UI", 26, QFont.Weight.Bold)
            p.setFont(big)
            p.setPen(theme.qc(theme.TEXT))
            area = QRectF(0, 0, self.width(), self.height() * (0.9 if self.sub_banner else 1.0))
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, self.banner)
            if self.sub_banner:
                p.setFont(QFont("Segoe UI", 13))
                p.setPen(theme.qc(theme.MUTED))
                p.drawText(QRectF(0, self.height() * 0.55, self.width(), 40), Qt.AlignmentFlag.AlignCenter, self.sub_banner)
