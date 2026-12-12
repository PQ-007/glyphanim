"""Sandbag. A boxer works a hanging heavy bag, on their toes, stepping in to
punch and back out; both are made of ЧИ ("you").

The bag is a pendulum on a chain. Wherever a fist sinks into it, it is pushed
back out (a stiff spring at the contact), so the jabs in the recording are
what swing it. The swing is simulated over several loops until it repeats,
then the last loop is used, so the GIF loops cleanly. Each landed punch
throws a few white glyphs off the bag.

    python3 sandbag.py [--gif]
"""

import math

import numpy as np

import font

font.use("small")  # small glyphs: the shapes are the picture

import engine as E  # noqa: E402
from engine import PALETTE as C  # noqa: E402
from figure import Body, FigureScene, Material, Motion, round_cone, run  # noqa: E402
from font import gid  # noqa: E402
from mocap import motion_file  # noqa: E402

WORD = "ЧИ"
P_BAG = 4
R = 0.17            # bag radius
HALF = 0.42         # half the length of the bag's straight part
CHAIN = 0.42        # anchor to the top of the bag
G, DAMP = 9.81, 1.6
STIFF = 260.0       # contact spring, per unit of bag mass (1/s^2): a heavy bag
SUB = 12            # physics substeps per frame
FISTS = ("LeftHand", "RightHand")


class Sandbag(FigureScene):
    rows, cols = 67, 90
    ss = 3

    def __init__(self):
        # A boxing session with real footwork: bouncing, stepping in to punch
        # and out again. Not pinned in place; the steps are the point.
        m = Motion(motion_file("14_03"), fps=20, lengths=(72,), liveliness=0.2, blend=12,
                   window=(22.0, 30.5))
        m.turn_to((1, 0, 0)).ground()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.body = Body(m.j, parts=(0, 1, 2, 2))
        self.bodies = [self.body]
        toks = list(WORD) + ["■"]
        self.materials = {
            0: Material(C["magenta"], toks, hot=0.08),
            1: Material(C["white"], toks),
            2: Material(C["cyan"], toks),
            P_BAG: Material(C["green"], toks, hot=0.1),
        }

        self.rest = self.place_bag()
        self.anchor = self.rest + np.array([0, HALF + R + CHAIN, 0])
        self.L = self.anchor[1] - self.rest[1]
        self.swing, self.hits = self.simulate()

        lo = np.array([m.P[..., 0].min() - 0.1, 0.0])
        hi = np.array([self.rest[0] + R + 0.25, self.anchor[1] + 0.05])
        aspect = (self.cols * font.CELL_W) / (self.rows * font.CELL_H)
        self.center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, self.rest[2]])
        self.half = 0.5 * max(hi[1] - lo[1], (hi[0] - lo[0]) / aspect) + 0.15
        self.n_slots = 60

    def place_bag(self, sink=0.05):
        """Hang the bag where the most punches land: try positions in front
        of the boxer and count punches (a fist at the peak of its reach) that
        end up to `sink` inside the bag, never letting the body touch it."""
        m, j = self.m, self.m.j
        peaks = []  # (fist position) at each punch's full extension
        for name in FISTS:
            tr = self.fist_track(name)
            ext = np.linalg.norm(tr - m.P[:, j[name.replace("Hand", "Arm")]], axis=1)
            thr = 0.85 * np.percentile(ext, 99)
            for f in range(m.n):
                a, b, c = ext[(f - 1) % m.n], ext[f], ext[(f + 1) % m.n]
                if b > thr and b >= a and b > c:
                    peaks.append(tr[f])
        peaks = np.array(peaks)
        torso = np.concatenate([m.P[:, j[k]] for k in ("Spine1", "Head", "Hips", "LeftLeg", "RightLeg")])
        best = None
        for x in np.arange(0.2, 1.2, 0.01):
            for z in np.arange(-0.5, 0.5, 0.01):
                body = np.hypot(torso[:, 0] - x, torso[:, 2] - z).min()
                if body < R + 0.12:
                    continue
                dist = np.hypot(peaks[:, 0] - x, peaks[:, 2] - z)
                n = int((dist < R - 0.01).sum())
                deep = float(np.clip(R - dist, 0, None).mean())
                key = (n, -abs(deep - sink))
                if best is None or key > best[0]:
                    best = (key, x, z)
        _, x, z = best
        self.n_peaks = len(peaks)
        return np.array([x, peaks[:, 1].mean() + 0.12, z])

    def fist_track(self, name):
        """The middle of the fist, a little past the wrist joint."""
        j = self.m.j
        return self.m.P[:, j[name]] * 0.5 + self.m.P[:, j[name.replace("Hand", "HandIndex1")]] * 0.5

    # ── the bag ─────────────────────────────────────────────────────────────
    def bag_center(self, d):
        """Bag centre for horizontal displacement d = (dx, dz) on its chain."""
        r = min(float(np.hypot(*d)), self.L * 0.95)
        drop = self.L - math.sqrt(self.L ** 2 - r * r)
        return self.rest + np.array([d[0], drop, d[1]])

    def simulate(self, loops=8):
        """Swing the bag through `loops` repeats of the clip; return the last
        loop's displacement per frame and the frames where a punch landed."""
        N, dt = self.n_frames, 1.0 / (self.fps * SUB)
        tracks = [self.fist_track(f) for f in FISTS]
        d, v = np.zeros(2), np.zeros(2)
        out, hits, touching = np.zeros((N, 2)), [], [False, False]
        for loop in range(loops):
            for f in range(N):
                if loop == loops - 1:
                    out[f] = d  # state at the start of frame f
                for s in range(SUB):
                    a = -(G / self.L) * d - DAMP * v
                    c = self.bag_center(d)
                    for k, tr in enumerate(tracks):
                        p = tr[f] * (1 - s / SUB) + tr[(f + 1) % N] * (s / SUB)
                        if abs(p[1] - c[1]) > HALF + R * 0.5:
                            continue
                        h = np.array([c[0] - p[0], c[2] - p[2]])
                        dist = float(np.hypot(*h))
                        pen = R - dist
                        if pen > 0 and dist > 1e-6:
                            a += STIFF * pen * h / dist
                            if not touching[k] and loop == loops - 1:
                                hits.append((f, k, p.copy(), h / dist))
                            touching[k] = True
                        elif pen < -0.03:
                            touching[k] = False
                    v += a * dt
                    d += v * dt
        self.seam = float(np.hypot(*(out[0] - d)))  # where the next loop would start
        return out, hits

    def update(self, frame):
        f = frame % self.n_frames
        self.X = self.m.P[f]
        self.body.pose(self.X)
        c = self.bag_center(self.swing[f])
        axis = c - self.anchor
        axis /= np.linalg.norm(axis)
        self.bag_top, self.bag_bot = c - axis * HALF, c + axis * HALF
        self.bag_c = c

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=6, fov=26, yaw_deg=18)

    def props(self, p):
        return [(round_cone(p, self.bag_top, self.bag_bot, R, R), P_BAG)]

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        rows, cols = glyph.shape
        # The chain, and the bracket it hangs from.
        top = self.bag_top + (self.bag_top - self.bag_bot) / np.linalg.norm(self.bag_top - self.bag_bot) * R
        for t in np.linspace(0, 1, 40):
            r, c = E.to_cell(self.cam, self.anchor * (1 - t) + top * t, rows, cols)
            if 0 <= r < rows and 0 <= c < cols and glyph[r, c] < 0:
                glyph[r, c] = gid("╎" if (r + frame // 2) % 3 else "│")
                color[r, c] = C["white"]
        r, c = E.to_cell(self.cam, self.anchor, rows, cols)
        for dc in range(-4, 5):
            if 0 <= r < rows and 0 <= c + dc < cols:
                glyph[r, c + dc] = gid("─")
                color[r, c + dc] = C["white"]
        # A floor line under the boxer.
        r, c = E.to_cell(self.cam, (self.m["Hips"][:, 0].mean(), 0, self.rest[2]), rows, cols)
        for dc in range(-12, 13):
            if 0 <= r + 1 < rows and 0 <= c + dc < cols and glyph[r + 1, c + dc] < 0:
                glyph[r + 1, c + dc] = gid("─" if abs(dc) < 9 else "╌")
                color[r + 1, c + dc] = C["magenta"]
        # White ticks where a punch just landed.
        N = self.n_frames
        marks = [E.to_cell(self.cam, p, rows, cols) for f, k, p, n in self.hits if 0 <= (frame - f) % N < 3]
        if marks:
            glyph, color = E.markers(glyph, color, marks, frame, N, extra=list(WORD))
        return glyph, color

    def particles(self, frame):
        """Each landed punch knocks a few glyphs off the far side of the bag."""
        N, out = self.n_frames, []
        for i, (f, k, p, n) in enumerate(self.hits):
            age = (frame - f) % N
            if age >= 10:
                continue
            rng = np.random.default_rng(1000 + i)
            for _ in range(7):
                spread = np.array([n[0], rng.uniform(-0.2, 0.6), n[1]]) + rng.normal(0, 0.35, 3)
                v = spread * rng.uniform(0.9, 2.0)
                a = age / self.fps
                pos = p + v * a + np.array([0, -1.5, 0]) * a * a
                ch = rng.choice(list(WORD) + ["■", "+", "·"])
                size = rng.uniform(0.9, 1.5) * (1 - age / 14)
                out.append(E.Particle(pos, ch, size, rng.uniform(-180, 180) * a, 1.0,
                                      C["white"] if age < 5 else C["green"]))
        return out


if __name__ == "__main__":
    run(Sandbag, __doc__)
