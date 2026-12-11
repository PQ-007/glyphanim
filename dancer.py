"""БҮЖИГ — a dancer driven by real motion capture (CMU mocap, subject 05,
modern dance), drawn as a glyph figure coloured by body part, shedding
glyphs from hands and feet as they move.

    python3 dancer.py path/to/05_02.bvh [--name NAME] [--gif]

Any CMU-skeleton BVH works; the loop is found automatically.
"""

import argparse
import math
import os

import numpy as np

import engine as E
import mocap
from engine import PALETTE as C
from font import gid

TAU = 2 * math.pi
PART_TORSO, PART_HEAD, PART_LEFT, PART_RIGHT = range(4)
PART_COLOR = {PART_TORSO: C["cyan"], PART_HEAD: C["white"],
              PART_LEFT: C["magenta"], PART_RIGHT: C["green"]}

WORD = "БҮЖИГ"
STREAM = list(WORD) + ["■", "#"]

# (from, to, r_from, r_to, part) — radii in metres.
BONES = []
for side, part in (("Left", PART_LEFT), ("Right", PART_RIGHT)):
    BONES += [
        (f"{side}UpLeg", f"{side}Leg", 0.078, 0.056, part),
        (f"{side}Leg", f"{side}Foot", 0.052, 0.038, part),
        (f"{side}Foot", f"{side}ToeBase", 0.04, 0.032, part),
        (f"{side}ToeBase", f"{side}ToeBase.end", 0.032, 0.026, part),
        (f"{side}Arm", f"{side}ForeArm", 0.047, 0.038, part),
        (f"{side}ForeArm", f"{side}Hand", 0.037, 0.029, part),
        (f"{side}Hand", f"{side}HandIndex1", 0.032, 0.022, part),
    ]
BONES += [
    ("LeftUpLeg", "RightUpLeg", 0.095, 0.095, PART_TORSO),   # pelvis
    ("Hips", "Spine", 0.105, 0.1, PART_TORSO),
    ("Spine", "Spine1", 0.1, 0.125, PART_TORSO),           # ribcage
    ("LeftArm", "RightArm", 0.068, 0.068, PART_TORSO),      # shoulder girdle
    ("Neck", "Head", 0.046, 0.048, PART_TORSO),
    ("Head", "Head.end", 0.085, 0.098, PART_HEAD),
]


def round_cone(p, a, b, r1, r2):
    """Tapered capsule between a (radius r1) and b (radius r2), exact (iq)."""
    ba = b - a
    l2 = ba @ ba
    if l2 < 1e-10:  # degenerate bone: a sphere
        return np.sqrt(np.einsum("ij,ij->i", p - a, p - a)) - max(r1, r2)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - y[:, None] * ba
    x2 = np.einsum("ij,ij->i", xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d = np.where(
        np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
        np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1,
                 (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))
    return d


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class Dancer:
    tmax = 9.0
    link_dist = 0.0

    def __init__(self, bvh, fps=20, rows=45, cols=60, loop_lengths=(60, 72, 84, 96)):
        sk = mocap.load_bvh(bvh)
        pos, ends = mocap.forward(sk)
        names = list(sk.names) + [f"{n}.end" for n in ends]
        allp = np.concatenate([pos] + [e[:, None] for e in ends.values()], 1)
        allp = mocap.resample(allp, sk.frame_time, 1.0 / fps)
        skip = int(0.7 * fps)  # past the opening T-pose
        ext = [sk.index[n] for n in ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")]
        _, start, L, seam, energy = mocap.best_loop(allp, sk.index["Hips"], ext, loop_lengths, fps, skip, tail=10)
        self.n_frames, self.fps = L, fps
        self.rows, self.cols = rows, cols
        self.loop_cost, self.loop_start, self.loop_energy = seam, start / fps, energy
        self.P = mocap.make_loop(allp, start, L, blend=10)
        self.j = {n: i for i, n in enumerate(names)}
        self.bones = [(self.j[a], self.j[b], r1, r2, part) for a, b, r1, r2, part in BONES]
        # The camera holds still, framed on everywhere the dance reaches.
        self.floor = self.P[..., 1].min()
        lo, hi = self.P.reshape(-1, 3).min(0), self.P.reshape(-1, 3).max(0)
        self.center = np.array([(lo[0] + hi[0]) / 2, (self.floor + hi[1]) / 2, (lo[2] + hi[2]) / 2])
        self.half = 0.56 * max(hi[1] - self.floor, hi[0] - lo[0]) + 0.08
        self.n_slots = 260

    # ── per-frame state ────────────────────────────────────────────────────
    def camera(self, frame):
        self.frame = frame
        self.X = self.P[frame % self.n_frames]
        lo, hi = self.X.min(0) - 0.16, self.X.max(0) + 0.16
        self.box = (lo + hi) / 2, (hi - lo) / 2
        tgt = self.center
        el = math.radians(7)
        fov = 24
        dist = self.half / math.tan(math.radians(fov / 2))
        eye = tgt + dist * np.array([0.0, math.sin(el), math.cos(el)])
        self.tmax = dist + 3.0
        self.cam = E.Camera(eye, tgt, fov_deg=fov)
        return self.cam

    def _bones(self, p):
        X = self.X
        return [round_cone(p, X[a], X[b], r1, r2) for a, b, r1, r2, _ in self.bones]

    def sdf(self, p):
        c, h = self.box
        q = np.abs(p - c) - h
        box = np.sqrt((np.maximum(q, 0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0)
        d = box + 0.05
        near = box < 0.05
        if near.any():
            ds = self._bones(p[near])
            acc = ds[0]
            for x in ds[1:]:
                acc = smin(acc, x, 0.025)
            d[near] = acc
        return d

    def surface(self, p, n, rd):
        ds = np.stack(self._bones(p), -1)
        k = ds.argmin(-1)
        parts = np.array([b[4] for b in self.bones])
        light = E._norm(np.array([-0.5, 0.55, 0.65]))
        lam = 0.15 + 0.85 * np.clip(n @ light, 0, 1)
        return {"part": parts[k], "shade": lam}

    # ── look ───────────────────────────────────────────────────────────────
    def style(self, cells, frame):
        N = self.n_frames
        shape = cells.cov.shape
        filled = cells.cov >= 0.3
        n1 = E.boil(frame, N, shape, 1)
        n2 = E.boil(frame, N, shape, 2)
        shade, part = cells.shade, cells.part

        glyph = np.full(shape, -1)
        color = np.zeros(shape + (3,), np.uint8)
        lit = filled & (shade > 0.55)
        mid = filled & ~lit & (shade > 0.32)
        dark = filled & ~lit & ~mid

        # Solid blocks carry the silhouette; the word lives in the half-light.
        block = lit & (n1 < 0.6)
        letters = (lit & ~block) | (mid & (n1 < 0.7))
        glyph = np.where(block, gid("■"), glyph)
        glyph = np.where(letters, E.word_stream(letters, STREAM, frame, N, salt=4), glyph)
        glyph = np.where(mid & ~letters, gid("+"), glyph)
        glyph = np.where(dark, np.where(n2 < 0.5, gid("+"), np.where(n2 < 0.85, gid("·"), gid(":"))), glyph)

        for k, col in PART_COLOR.items():
            color[filled & (part == k)] = col
        return glyph, color

    def decorate(self, cells, glyph, color, frame):
        glyph, color = E.outlines(cells, glyph, color, frame, self.n_frames,
                                  colors=[C["green"], C["magenta"], C["cyan"]],
                                  weights=[0.45, 0.4, 0.15], p_line=0.28, p_ghost=0.05, p_inner=0.6)
        # White ticks where a foot is planted.
        anchors = []
        for toe in ("LeftToeBase", "RightToeBase"):
            p = self.X[self.j[toe]]
            if p[1] - self.floor < 0.06:
                r, c = E.to_cell(self.cam, p, self.rows, self.cols)
                anchors.append((r + 1, c))
        return E.markers(glyph, color, anchors, frame, self.n_frames, extra=list(WORD))

    # ── particles: shed by fast hands and feet ─────────────────────────────
    EMITTERS = [("LeftHandIndex1", PART_LEFT), ("RightHandIndex1", PART_RIGHT),
                ("LeftToeBase", PART_LEFT), ("RightToeBase", PART_RIGHT),
                ("Head.end", PART_HEAD)]

    def particles(self, frame):
        N, fps = self.n_frames, self.fps
        periods = tuple(p for p in (10, 12, 15, 20, 24) if N % p == 0)
        out = []
        for i in range(self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=periods)
            rng = np.random.default_rng(seed)
            birth = (frame - age) % N
            name, part = self.EMITTERS[int(rng.random() * len(self.EMITTERS))]
            j = self.j[name]
            p0 = self.P[birth, j]
            v = (self.P[(birth + 1) % N, j] - self.P[(birth - 1) % N, j]) * fps / 2
            speed = float(np.linalg.norm(v))
            # Only fast-moving limbs shed; a still hand leaves nothing.
            if rng.random() > np.clip((speed - 0.6) / 1.6, 0, 1):
                continue
            a = age / fps
            lf = age / period
            p = p0 + v * 0.35 * a + rng.normal(0, 0.03, 3) + np.array([0, 0.12, 0]) * a * a
            p += rng.normal(0, 1, 3) * 0.12 * a
            ch = rng.choice(list(WORD) + ["■", "+", "#", "·", "×", "▪"])
            col = PART_COLOR[part] if rng.random() < 0.7 else C["white"]
            if lf > 0.85:
                ch = "·"
            size = rng.uniform(0.4, 1.0) * (1 - 0.55 * lf)
            ang = rng.uniform(-30, 30) + rng.uniform(-240, 240) * a
            tumble = abs(math.cos(rng.uniform(0, TAU) + rng.uniform(-5, 5) * a))
            out.append(E.Particle(p, ch, size, ang, max(0.2, tumble), col))
        return out

    def link_color(self, a, b):
        return a.color


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("bvh")
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--name", default="dancer")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--preview")
    ap.add_argument("--jobs", type=int)
    args = ap.parse_args()

    scene = Dancer(args.bvh, fps=args.fps)
    print(f"  loop: {scene.n_frames} frames from {scene.loop_start:.2f}s "
          f"(seam {scene.loop_cost:.3f} m, limbs moving {scene.loop_energy:.2f} m/s)")
    mp4 = E.render(scene, os.path.join(args.out, args.name), scene.rows, scene.cols,
                   args.scale, args.fps, preview=args.preview, gif=args.gif, jobs=args.jobs)
    print(mp4)


if __name__ == "__main__":
    main()
