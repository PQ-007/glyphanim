"""The twin that predicts. A person and their copy made of bits stand either
side of a pane of glass. The copy is the same recorded motion, mirrored,
running a moment ahead: it moves first. The person is tracked (white
reticles on head and hands), and dotted lines map each tracked point onto
the copy.

For "Хэрэв AI таныг илүү ойлгож байвал...".

    python3 twin.py [--gif]
"""

import math
import os

import numpy as np

import engine as E
from engine import PALETTE as C
from mocap import motion_file
from figure import (TAU, FigureScene, Material, Motion, Body, reticle, run)
from font import gid

HERE = os.path.dirname(os.path.abspath(__file__))
LEAD = 6          # frames the copy runs ahead (0.3 s at 20 fps)
GAP = 0.46        # each figure's distance from the glass


class Twin(FigureScene):
    def __init__(self):
        m = Motion(motion_file("15_11"), fps=20, lengths=(60, 72, 84, 96),
                   window=(1.5, 19.0), liveliness=0.3)  # the window-washing sweeps
        m.turn_to((0, 0, 1)).ground(at=(-GAP, 0.0))
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.person = Body(m.j, parts=(0, 1, 2, 2))
        self.copy = Body(m.j, parts=(4, 5, 4, 4))
        self.bodies = [self.person, self.copy]
        self.materials = {
            0: Material(C["cyan"], list("ХҮН") + ["■"], hot=0.1),
            1: Material(C["white"], list("ХҮН") + ["■"]),
            2: Material(C["magenta"], list("ХҮН") + ["■"]),
            4: Material(C["green"], list("ХУУЛБАР") + ["■"], dark=("0", "1", "·")),
            5: Material(C["white"], list("ХУУЛБАР") + ["■"], dark=("0", "1", "·")),
        }
        allp = np.concatenate([m.P, m.P * np.array([-1, 1, 1])], 1).reshape(-1, 3)
        lo, hi = allp.min(0), allp.max(0)
        self.center = np.array([0.0, hi[1] * 0.5, 0.0])
        self.half = 0.62 * max(hi[1], hi[0] - lo[0]) + 0.12
        self.n_slots = 36

    def mirrored(self, frame):
        return self.m.P[(frame + LEAD) % self.n_frames] * np.array([-1, 1, 1])

    def update(self, frame):
        self.X = self.m.P[frame % self.n_frames]
        self.Y = self.mirrored(frame)
        self.person.pose(self.X)
        self.copy.pose(self.Y)

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=6, fov=24)

    TRACKED = ("Head.end", "LeftHand", "RightHand")

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        # The glass: a broken vertical line down the middle.
        top, _ = E.to_cell(self.cam, (0, self.m.P[..., 1].max() + 0.1, 0), rows, cols)
        bot, gc = E.to_cell(self.cam, (0, 0, 0), rows, cols)
        flick = E.boil(frame, self.n_frames, (rows, 1), 21)[:, 0]
        for r in range(max(0, top), min(rows, bot + 1)):
            if flick[r] < 0.82:
                glyph[r, gc] = gid("╎" if flick[r] < 0.6 else "│")
                color[r, gc] = C["white"] if flick[r] < 0.12 else C["cyan"]
        # A floor line under each figure.
        for x0 in (-GAP, GAP):
            r, c = E.to_cell(self.cam, (x0, 0, 0), rows, cols)
            for dc in range(-5, 6):
                if 0 <= r + 1 < rows and 0 <= c + dc < cols and glyph[r + 1, c + dc] < 0:
                    glyph[r + 1, c + dc] = gid("─" if abs(dc) < 4 else "╌")
                    color[r + 1, c + dc] = C["magenta"] if x0 < 0 else C["green"]
        # The person is tracked.
        for name in self.TRACKED:
            rc = E.to_cell(self.cam, self.X[self.m.j[name]], rows, cols)
            glyph, color = reticle(glyph, color, rc)
        return glyph, color

    def overlay(self, img, to_px, cells, scale):
        """Dotted lines from each tracked point to the same point on the copy."""
        names = [self.m.j[n] for n in self.TRACKED]
        X0, Y0, _ = to_px(self.X[names])
        X1, Y1, _ = to_px(self.Y[names])
        px = img.load()
        W, H = img.size
        step = 4 * scale
        phase = (self.frame % 4) * scale  # dots creep from person to copy
        for x0, y0, x1, y1 in zip(X0, Y0, X1, Y1):
            L = math.hypot(x1 - x0, y1 - y0)
            for t in np.arange(phase, L, step):
                x = int(x0 + (x1 - x0) * t / L)
                y = int(y0 + (y1 - y0) * t / L)
                for dx in range(scale):
                    for dy in range(scale):
                        if 0 <= x + dx < W and 0 <= y + dy < H and px[x + dx, y + dy] == (0, 0, 0):
                            px[x + dx, y + dy] = C["cyan"]

    def ribbons(self, frame):
        """What the copy predicts arcs over the glass into the person's head."""
        j = self.m.j["Head.end"]
        a = self.X[j] + np.array([0, 0.05, 0])   # laid person -> copy so it reads
        b = self.Y[j] + np.array([0, 0.05, 0])   # front-on; it scrolls copy -> person
        ctrl = (a + b) / 2 + np.array([0, 0.75, 0.25])
        t = np.linspace(0, 1, 60)[:, None]
        curve = (1 - t) ** 2 * a + 2 * (1 - t) * t * ctrl + t * t * b
        grow = lambda f: min(1.0, f * 6, (1 - f) * 6)
        out = []
        for k, col in enumerate((C["white"], C["green"])):
            off = np.array([0, 0.13 * (0.5 - k), 0])
            out += E.ribbon(curve + off, "ТААМАГ+", 0.11, frame, self.n_frames, col, laps=-2,
                            twist=1.4, scale=grow)
        return out

    def particles(self, frame):
        """The copy sheds bits from its head and hands."""
        N, fps = self.n_frames, self.fps
        out = []
        src = [self.m.j[n] for n in ("Head.end", "LeftHand", "RightHand")]
        for i in range(self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=(12, 15, 20, 24))
            rng = np.random.default_rng(seed)
            birth = (frame - age) % N
            j = src[int(rng.random() * len(src))]
            p0 = self.mirrored(birth)[j]
            a, lf = age / fps, age / period
            p = p0 + np.array([rng.normal(0.08, 0.06), rng.uniform(0.1, 0.35), rng.normal(0, 0.05)]) * a
            ch = rng.choice(["0", "1", "1", "0", "·", "■"])
            col = C["green"] if rng.random() < 0.75 else C["white"]
            size = rng.uniform(0.4, 0.85) * (1 - 0.5 * lf)
            ang = rng.uniform(-200, 200) * a
            tumble = abs(math.cos(rng.uniform(0, TAU) + rng.uniform(-5, 5) * a))
            out.append(E.Particle(p, "·" if lf > 0.85 else ch, size, ang, max(0.2, tumble), col))
        return out


if __name__ == "__main__":
    run(Twin, __doc__)
