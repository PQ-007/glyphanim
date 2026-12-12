"""Шидтэн (the sorcerer). A figure made of ШИДТЭН casts a spell; between
their hands a structure assembles itself, an icosahedron whose edges are
built of БҮТЭЭ ("build"), turning as sparks run from the fingertips into
it. Engineering, seen from outside, looks like magic.

For "Шидтэн".

    python3 wizard.py [--gif]
"""

import math

import numpy as np

import engine as E
from engine import PALETTE as C
from figure import TAU, Body, FigureScene, Material, Motion, round_cone, run
from mocap import motion_file

P_EDGE, P_NODE = 4, 5
ICO_R = 0.24       # circumradius of the conjured icosahedron
EDGE_R = 0.022


def icosahedron():
    p = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
                  [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float)
    v /= np.linalg.norm(v[0])
    d = np.linalg.norm(v[:, None] - v[None], axis=-1)
    edges = [(i, k) for i in range(12) for k in range(i + 1, 12) if abs(d[i, k] - d[d > 0].min()) < 1e-6]
    return v, edges


def rot(ax, ay):
    ca, sa, cb, sb = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    return Ry @ Rx


class Wizard(FigureScene):
    def __init__(self):
        m = Motion(motion_file("120_03"), fps=20, lengths=(60, 72, 84, 96), liveliness=0.25, blend=10)
        m.turn_to((1, 0, 0)).ground()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.body = Body(m.j, parts=(0, 1, 2, 2))
        self.bodies = [self.body]
        toks = list("ШИДТЭН") + ["■"]
        build = list("БҮТЭЭ") + ["■"]
        self.materials = {
            0: Material(C["magenta"], toks, hot=0.08),
            1: Material(C["white"], toks),
            2: Material(C["cyan"], toks),
            P_EDGE: Material(C["green"], build, block=0.25),
            P_NODE: Material(C["white"], ["■", "◆"], block=0.6),
        }
        self.V, self.E = icosahedron()
        # The spell hangs just past the reach of the casting hands, hovering.
        j = m.j
        hands = np.concatenate([m.P[:, j["LeftHand"]], m.P[:, j["RightHand"]]])
        reach = hands[hands[:, 0] > np.percentile(hands[:, 0], 85)]
        spot = np.array([hands[:, 0].max() + ICO_R + 0.18, reach[:, 1].mean() + 0.1, reach[:, 2].mean()])
        t = np.arange(m.n) / m.n
        self.focus = spot + np.stack([np.zeros_like(t), 0.05 * np.sin(TAU * t), np.zeros_like(t)], 1)
        P = np.concatenate([m.P.reshape(-1, 3), self.focus + ICO_R * 1.3, self.focus - ICO_R * 1.3])
        lo, hi = P.min(0), P.max(0)
        self.center = (lo + hi) / 2
        self.half = (hi[1] - lo[1]) * 0.55 + 0.1
        self.n_slots = 90

    def update(self, frame):
        f = frame % self.n_frames
        self.X = self.m.P[f]
        self.body.pose(self.X)
        t = frame / self.n_frames
        pulse = 1 + 0.06 * math.sin(TAU * 2 * t)
        self.R = rot(TAU * t, TAU * 2 * t)
        self.nodes = self.focus[f] + (self.V @ self.R.T) * ICO_R * pulse

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=6, fov=26, yaw_deg=14)

    def props(self, p):
        n = self.nodes
        lo, hi = n.min(0) - 0.08, n.max(0) + 0.08
        d_edge = np.full(len(p), np.inf)
        near = np.all((p > lo) & (p < hi), axis=1)
        if near.any():
            q = p[near]
            d = np.full(len(q), np.inf)
            for a, b in self.E:
                d = np.minimum(d, round_cone(q, n[a], n[b], EDGE_R, EDGE_R))
            d_edge[near] = d
            dn = np.min(np.linalg.norm(q[:, None] - n[None], axis=-1), axis=1) - EDGE_R * 2.1
            d_node = np.full(len(p), np.inf)
            d_node[near] = dn
        else:
            d_node = np.full(len(p), np.inf)
        # outside the box: a safe distance to it
        out = ~near
        if out.any():
            gap = np.linalg.norm(np.maximum(np.maximum(lo - p[out], p[out] - hi), 0), axis=1) + 0.01
            d_edge[out] = gap
            d_node[out] = gap
        return [(d_edge, P_EDGE), (d_node, P_NODE)]

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        anchors = [E.to_cell(self.cam, self.X[self.m.j[n]], rows, cols) for n in ("LeftHand", "RightHand")]
        return E.markers(glyph, color, anchors, frame, self.n_frames)

    def particles(self, frame):
        """Sparks run from the fingertips into the structure."""
        N, fps, j = self.n_frames, self.fps, self.m.j
        out = []
        periods = tuple(q for q in (10, 12, 15, 20) if N % q == 0)
        for i in range(self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=periods)
            rng = np.random.default_rng(seed)
            birth = (frame - age) % N
            hand = self.m.P[birth, j["LeftHand" if i % 2 else "RightHand"]]
            t = age / period
            target = self.focus[frame % N] + rng.normal(0, 0.08, 3)
            ctrl = (hand + target) / 2 + rng.normal(0, 0.15, 3) + np.array([0, 0.15, 0])
            p = (1 - t) ** 2 * hand + 2 * (1 - t) * t * ctrl + t * t * target
            ch = rng.choice(["+", "·", "◆", "■", "Б", "Ү"])
            col = C["white"] if t > 0.7 else (C["cyan"] if i % 3 else C["green"])
            size = rng.uniform(0.5, 1.0) * (0.5 + 0.5 * math.sin(math.pi * t))
            out.append(E.Particle(p, ch, size, rng.uniform(-90, 90) + 200 * t, 1.0, col))
        return out


if __name__ == "__main__":
    run(Wizard, __doc__)
