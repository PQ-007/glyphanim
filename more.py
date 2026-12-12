"""Олон зүйлс ("many things"). A runner made of ИЛҮҮ ("more") runs flat
out and goes nowhere: a stick strapped to their back dangles the next
"more" just ahead of their face, always the same distance away, while the
many things of the world stream past.

For "Олон зүйлс" (Илүү, илүү, илүү…).

    python3 more.py [--gif]
"""

import math

import numpy as np

import engine as E
from engine import PALETTE as C
from figure import TAU, Body, FigureScene, Material, Motion, round_cone, run
from font import gid
from mocap import motion_file

P_ROD, P_BOB = 4, 5
STRIDES = 4           # stride loops per GIF loop
THINGS = list("ИЛҮҮ") + ["$", "%", "@", "♥", "¶", "■", "◆", "+", "#", "×"]


class More(FigureScene):
    def __init__(self):
        m = Motion(motion_file("09_02"), fps=20, lengths=tuple(range(11, 18)), liveliness=0.0,
                   blend=3, skip=0.0)
        m.turn_to((1, 0, 0)).ground().treadmill()
        self.m, self.fps = m, m.fps
        self.n_frames = m.n * STRIDES
        self.body = Body(m.j, parts=(0, 1, 2, 2))
        self.bodies = [self.body]
        toks = list("ИЛҮҮ") + ["■"]
        self.materials = {
            0: Material(C["magenta"], toks, hot=0.08),
            1: Material(C["white"], toks),
            2: Material(C["cyan"], toks),
            P_ROD: Material(C["white"], ["│", "■"], block=0.5),
            P_BOB: Material(C["green"], toks, block=0.3),
        }
        hips = m["Hips"].mean(0)
        top = m.P[..., 1].max()
        self.center = np.array([hips[0] + 0.3, top * 0.64, hips[2]])
        self.half = top * 0.62
        self.speed = 2.6  # m/s the world streams past
        self.n_slots = 70

    def update(self, frame):
        f = frame % self.m.n
        X = self.X = self.m.P[f]
        self.body.pose(X)
        j = self.m.j
        back = X[j["Spine1"]] + np.array([-0.13, 0.04, 0])
        over = X[j["Head"]] + np.array([-0.02, 0.32, 0])
        tip = X[j["Head"]] + np.array([0.78, 0.36, 0])
        # The bait lags the runner's bounce a little and swings.
        t = frame / self.n_frames
        lag = self.m.P[(f - 2) % self.m.n, j["Head"]][1] - X[j["Head"]][1]
        self.bob = tip + np.array([0.05 * math.sin(TAU * STRIDES * t), -0.3 + 0.5 * lag, 0])
        self.rod = (back, over, tip)

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=5, fov=26, yaw_deg=12)

    def props(self, p):
        back, over, tip = self.rod
        rod = np.minimum(round_cone(p, back, over, 0.018, 0.016), round_cone(p, over, tip, 0.016, 0.012))
        bob = np.linalg.norm(p - self.bob, axis=1) - 0.085
        return [(rod, P_ROD), (bob, P_BOB)]

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        # The string from the tip of the stick to the bait.
        tip = self.rod[2]
        for t in np.linspace(0, 1, 16):
            r, c = E.to_cell(self.cam, tip * (1 - t) + (self.bob + np.array([0, 0.085, 0])) * t, rows, cols)
            if 0 <= r < rows and 0 <= c < cols and glyph[r, c] < 0:
                glyph[r, c] = gid("╎")
                color[r, c] = C["white"]
        # The ground runs back under the runner, a dash a frame.
        r, _ = E.to_cell(self.cam, (self.center[0], 0, self.center[2]), rows, cols)
        if 0 <= r + 1 < rows:
            for c in range(cols):
                if glyph[r + 1, c] < 0 and (c + frame) % 4 < 2:
                    glyph[r + 1, c] = gid("─")
                    color[r + 1, c] = C["green"] if (c + frame) % 12 < 2 else C["cyan"]
        return glyph, color

    def particles(self, frame):
        """The many things stream past, from ahead to behind."""
        N, out = self.n_frames, []
        periods = tuple(q for q in (12, 15, 20, 30) if N % q == 0) or (N,)
        span = 5.0
        for i in range(self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=periods)
            rng = np.random.default_rng(seed)
            z = rng.uniform(-1.6, 0.9)
            x = self.center[0] + span / 2 - span * age / period
            y = rng.uniform(0.05, 2.1)
            near = (z + 1.6) / 2.5
            ch = rng.choice(THINGS)
            col = [C["white"], C["cyan"], C["green"], C["magenta"]][int(rng.choice(4, p=[0.35, 0.3, 0.2, 0.15]))]
            size = (0.45 + 0.9 * near) * rng.uniform(0.7, 1.1)
            spin = rng.uniform(-120, 120) * age / self.fps
            out.append(E.Particle(np.array([x, y, z]), ch, size, spin, 1.0, col))
        return out


if __name__ == "__main__":
    run(More, __doc__)
