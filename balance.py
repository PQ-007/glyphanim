"""Арга билиг. A tai chi figure made of the word for balance; each hand
draws its half of the pair through the air behind it — АРГА from one, БИЛИГ
from the other — as ribbons of text laid on the path the hand just took,
flung wider the older they are.

    python3 balance.py [--gif]
"""

import os

import numpy as np

import engine as E
from engine import PALETTE as C
from mocap import motion_file
from figure import Body, FigureScene, Material, Motion, reticle, run

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIL = 44            # frames of hand path each ribbon spans
HEIGHT = 0.125         # letter height, metres


class Balance(FigureScene):
    def __init__(self):
        m = Motion(motion_file("12_04"), fps=20, lengths=(72, 84, 96),
                   liveliness=0.25, blend=12, window=(136.0, 148.0))
        m.turn_to((0.25, 0, 1)).ground()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.body = Body(m.j, parts=(0, 1, 2, 3))
        self.bodies = [self.body]
        word = list("ТЭНЦЭЛ") + ["■"]
        self.materials = {
            0: Material(C["magenta"], word, hot=0.08),
            1: Material(C["white"], word),
            2: Material(C["green"], word),
            3: Material(C["cyan"], word),
        }
        hi = m.P[..., 1].max()
        self.center = np.array([m["Hips"][:, 0].mean(), hi * 0.52, m["Hips"][:, 2].mean()])
        self.half = hi * 0.78
        self.reversed = self._orient()

    def _orient(self):
        """Per hand: does its ribbon, laid oldest to newest, run right to
        left on screen over the loop (and so read backwards)?"""
        cam = self.fixed_camera(self.center, self.half, el_deg=8, fov=26, yaw_deg=0)
        out = {}
        for joint in ("LeftHand", "RightHand"):
            dx = 0.0
            for f in range(0, self.n_frames, 4):
                self.update(f)
                path = self.flung(joint, f)
                sx, _, _ = cam.project(path[[0, -1]])
                dx += sx[1] - sx[0]
            out[joint] = dx < 0
        return out

    def update(self, frame):
        self.X = self.m.P[frame % self.n_frames]
        self.body.pose(self.X)

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=8, fov=26, yaw_deg=0)

    def flung(self, joint, frame, gain=1.1, lift=0.2):
        """The hand's recent path, pushed out from the body the older it is."""
        path = self.trail(self.m, joint, frame, TRAIL)
        core = self.X[self.m.j["Spine1"]]
        age = np.linspace(1, 0, len(path))[:, None]
        out = core + (path - core) * (1 + gain * age ** 1.5)
        out[:, 1] += lift * age[:, 0] ** 2
        return out

    def ribbons(self, frame):
        N = self.n_frames
        q = []
        fade = lambda f: min(1.0, f * 4) * (0.45 + 0.55 * f)   # small at the old end
        up = np.array([0.0, 1.0, 0.0])
        for joint, text, cols, tw in (("LeftHand", "АРГА+", (C["white"], C["magenta"]), 0.8),
                                      ("RightHand", "БИЛИГ+", (C["cyan"], C["green"]), -0.8)):
            path = self.flung(joint, frame)
            laps, sc = -3, fade
            if self.reversed[joint]:  # run it hand-outward so it reads front-on
                path, laps = path[::-1], 3
                sc = lambda f: fade(1 - f)
            for strand, col in enumerate(cols):
                off = up * HEIGHT * 1.15 * (0.5 - strand)
                q += E.ribbon(path + off, text, HEIGHT, frame, N, col, laps=laps, twist=tw, scale=sc)
        return q

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        for name in ("LeftHand", "RightHand"):
            glyph, color = reticle(glyph, color, E.to_cell(self.cam, self.X[self.m.j[name]], rows, cols))
        return glyph, color


if __name__ == "__main__":
    run(Balance, __doc__)
