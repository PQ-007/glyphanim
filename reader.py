"""Reader -> network. A figure sits hunched over an open book. Letters lift off
the pages and arc into their face; from the back of their head the same
letters leave as bits and wire themselves into a network: book, internet,
AI.

For "Номоос интернет, интернетээс хиймэл оюун хүртэл".

    python3 reader.py [--gif]
"""

import math
import os

import numpy as np

import engine as E
from engine import PALETTE as C
from mocap import motion_file
from figure import (TAU, Body, FigureScene, Material, Motion, length, run)

HERE = os.path.dirname(os.path.abspath(__file__))
P_BOOK, P_COVER, P_STOOL = 6, 7, 8
WORD = "НОМ"
LETTERS = "НОМАБВГДЕЖЗИКЛӨПРСТҮФХЦЧШЭЮЯ"
BITS = ["0", "1", "0", "1", "#", "+", "■", "▪", "×"]

BOOK_W, BOOK_H, BOOK_V = 0.24, 0.18, 0.3   # half-width per page, half-height, V tilt


def norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


class Reader(FigureScene):
    link_dist = 0.06

    def __init__(self):
        m = Motion(motion_file("13_04"), fps=20, lengths=(60, 72, 84),
                   window=(12.5, 18.8), liveliness=0.0, blend=12)
        m.turn_to((1, 0, 0)).ground()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.body = Body(m.j, parts=(0, 1, 2, 2))
        self.bodies = [self.body]
        self.materials = {
            0: Material(C["cyan"], list("УНШИ") + ["■"], hot=0.1),
            1: Material(C["white"], list("УНШИ") + ["■"]),
            2: Material(C["magenta"], list("УНШИ") + ["■"]),
            P_BOOK: Material(C["cyan"], ["·"], block=0.0, mid="·", dark=("·", "·", " "),
                             text_tokens=list(WORD) + list("АБВГ"), text_color=C["white"]),
            P_COVER: Material(C["cyan"], ["■", "▪"], block=0.7),
            P_STOOL: Material(C["green"], ["·"], block=0.0, mid="·", dark=("·", " ", " ")),
        }
        hips = m["Hips"]
        self.seat = np.array([hips[:, 0].mean() - 0.04, hips[:, 1].min() - 0.13, hips[:, 2].mean()])
        self.books = [self.book_frame(f) for f in range(m.n)]
        allp = m.P.reshape(-1, 3)
        lo, hi = allp.min(0), allp.max(0)
        self.center = np.array([(lo[0] + hi[0]) / 2 - 0.25, hi[1] * 0.7, (lo[2] + hi[2]) / 2])
        self.half = 1.25
        self.n_slots = 150

    def book_frame(self, f):
        """The book on the lap, opened toward the face: (origin, u across the
        spread, v along the spine, n out of the pages)."""
        X, j = self.m.P[f], self.m.j
        o = X[j["LeftHand"]] + np.array([0.16, -0.1, 0.16])
        cam = np.array([math.sin(math.radians(28)), 0.17, math.cos(math.radians(28))])
        n = norm(norm(X[j["Head"]] - o) + 0.9 * cam)
        a = np.array([0.0, 1.0, 0.0])
        a = norm(a - (a @ n) * n)
        u = np.cross(n, a)
        return o, u, a, n

    def update(self, frame):
        f = frame % self.n_frames
        self.X = self.m.P[f]
        self.body.pose(self.X)
        self.book = self.books[f]

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=10, fov=26, yaw_deg=28)

    def _book_local(self, p):
        o, u, v, n = self.book
        q = p - o
        return q @ u, q @ v, q @ n

    def props(self, p):
        bu, bv, bn = self._book_local(p)
        surf = bn - BOOK_V * np.abs(bu)
        pages = np.maximum.reduce([np.abs(surf) - 0.012, np.abs(bu) - BOOK_W, np.abs(bv) - BOOK_H]) * 0.85
        cover = np.maximum.reduce([np.abs(surf + 0.022) - 0.008, np.abs(bu) - BOOK_W - 0.015,
                                   np.abs(bv) - BOOK_H - 0.015]) * 0.85
        s = self.seat
        r = np.hypot(p[:, 0] - s[0], p[:, 2] - s[2])
        stool = np.maximum(r - 0.17, np.maximum(p[:, 1] - s[1], -p[:, 1]))
        return [(pages, P_BOOK), (cover, P_COVER), (stool, P_STOOL)]

    def prop_surface(self, p, part, n):
        text = np.zeros(len(p))
        on = part == P_BOOK
        if on.any():
            bu, bv, _ = self._book_local(p[on])
            line = (bv + BOOK_H) / 0.045
            text[on] = (np.abs(bu) > 0.025) & (np.abs(bu) < BOOK_W - 0.02) & ((line - np.floor(line)) < 0.55)
        return {"text": text}

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        rc = E.to_cell(self.cam, self.X[self.m.j["Head.end"]] + np.array([-0.08, 0.02, 0]), rows, cols)
        return E.markers(glyph, color, [rc], frame, self.n_frames, extra=list(WORD))

    # ── particles ──────────────────────────────────────────────────────────
    def particles(self, frame):
        N, fps = self.n_frames, self.fps
        j = self.m.j
        out = []
        periods = tuple(p for p in (12, 15, 20, 21, 24, 28, 30, 36, 42) if N % p == 0)
        # With ribbons on, the letters travel on the НОМ ribbon instead.
        for i in range(56 if getattr(self, "use_ribbons", True) else 0, self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=periods)
            rng = np.random.default_rng(seed)
            birth = (frame - age) % N
            lf = age / period
            a = age / fps
            X0 = self.m.P[birth]
            if i < 56:
                # Reading: a letter leaves the page and arcs into the face.
                o, u, v, n = self.books[birth]
                src = o + u * rng.uniform(-BOOK_W, BOOK_W) * 0.85 + v * rng.uniform(-BOOK_H, BOOK_H) * 0.8 + n * 0.03
                head = self.X[j["Head"]]
                face = head + norm(self.X[j["Head"]] - self.X[j["Neck"]]) * 0.02 + np.array([0.09, -0.02, 0])
                ctrl = (src + face) / 2 + np.array([rng.uniform(0.15, 0.35), rng.uniform(0.3, 0.5), rng.normal(0.05, 0.12)])
                t = min(1.0, lf * 1.15)
                p = (1 - t) ** 2 * src + 2 * (1 - t) * t * ctrl + t * t * face
                if t >= 1.0:
                    continue  # read
                ch = rng.choice(list(WORD * 3 + LETTERS))
                col = C["white"] if t < 0.5 else C["cyan"]
                size = rng.uniform(0.55, 1.0) * (0.55 + 0.45 * math.sin(math.pi * t))
                out.append(E.Particle(p, ch, size, rng.uniform(-40, 40) + 120 * a, 1.0, col))
            else:
                # Thinking: bits leave the back of the head and link up.
                back = X0[j["Head"]] + np.array([-0.1, 0.06, rng.normal(0, 0.05)])
                v0 = np.array([rng.uniform(-0.5, -0.15), rng.uniform(0.15, 0.45), rng.normal(0, 0.15)])
                p = back + v0 * a + np.array([-0.05, 0.12, 0]) * a * a
                p[0] += 0.05 * math.sin(2.3 * a + rng.uniform(0, TAU))
                ch = rng.choice(BITS)
                col = [C["green"], C["cyan"], C["magenta"]][int(rng.choice(3, p=[0.45, 0.35, 0.2]))]
                if lf < 0.12:
                    col = C["white"]
                if lf > 0.9:
                    ch = "·"
                size = rng.uniform(0.4, 1.0) * min(1.0, 0.5 + lf * 5) * (1 - 0.45 * lf)
                ang = rng.uniform(-30, 30) + rng.uniform(-150, 150) * a
                tumble = abs(math.cos(rng.uniform(0, TAU) + rng.uniform(-3, 3) * a))
                out.append(E.Particle(p, ch, size, ang, max(0.25, tumble), col,
                                      link=(0.15 < lf < 0.88 and rng.random() < 0.45)))
        return out

    def ribbons(self, frame):
        N, j = self.n_frames, self.m.j
        o, u, v, n = self.book
        head = self.X[j["Head"]]
        face = head + np.array([0.1, -0.03, 0])
        src = o + n * 0.05
        ctrl = (src + face) / 2 + np.array([0.3, 0.32, 0.12])
        t = np.linspace(0, 1, 50)[:, None]
        read = (1 - t) ** 2 * src + 2 * (1 - t) * t * ctrl + t * t * face
        into = lambda f: min(1.0, f * 5, (1 - f) * 3.5)
        out = E.ribbon(read, "НОМ+", 0.075, frame, N, C["white"], laps=3, twist=0.6, scale=into)
        # From the back of the head: a widening spiral of what it became.
        back = head + np.array([-0.12, 0.08, 0])
        s = np.linspace(0, 1, 140)[:, None]
        ang = s * TAU * 1.35
        rad = 0.08 + 0.45 * s
        spiral = back + np.concatenate([-0.45 * s - rad * 0.4 * np.cos(ang), 0.72 * s, rad * np.sin(ang)], 1)
        spiral = spiral[::-1]  # laid far end -> head, so it reads front-on; scrolls outward
        grow = lambda f: min(1.0, (1 - f) * 8) * (0.55 + 0.6 * (1 - f))
        out += E.ribbon(spiral, "ИНТЕРНЕТ+ХИЙМЭЛ ОЮУН+", 0.085, frame, N, C["cyan"], laps=-1,
                        twist=0.8, scale=grow, colors=(C["cyan"], C["green"]))
        return out

    def link_color(self, a, b):
        return C["green"] if a.color == C["magenta"] else a.color


if __name__ == "__main__":
    run(Reader, __doc__)
