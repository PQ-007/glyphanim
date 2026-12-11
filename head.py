"""ОЮУН — a bust whose head slowly turns while the back of the skull comes
apart into glyphs that rise, turn into bits and wire into a network.

    python3 head.py [--out DIR] [--name NAME] [--gif] [--preview sheet.png]
"""

import argparse
import math
import os

import numpy as np

import engine as E
from engine import PALETTE as C
from font import gid

TAU = 2 * math.pi

PART_SKIN, PART_SHADOW, PART_BODY = range(3)

WORD = "ОЮУН"
STREAM = ["О", "Ю", "У", "Н", "■", "#"]
LETTERS = "ОЮУНАБВГДЕЖЗИКЛМӨПРСТҮФХЦЧШЭЯ"
BITS = ["0", "1", "0", "1", "#", "+", "×", "■", "▪", "*", "♥"]


# ── SDF toolkit ──────────────────────────────────────────────────────────────

def length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def sphere(p, c, r):
    return length(p - c) - r


def ellipsoid(p, c, r):
    q = (p - c) / r
    k0 = length(q)
    k1 = length(q / r)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def capsule(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return length(pa - h[:, None] * ba) - r


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def value_noise(p, salt=0):
    """Trilinear value noise on an integer lattice."""
    i = np.floor(p).astype(int)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * E.hash01(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, salt)
    return out


# ── the head (local space: x to its left ear, y up, z out of the face) ──────

def head_sdf(p):
    d = ellipsoid(p, np.array([0, 0.16, -0.06]), np.array([0.34, 0.41, 0.44]))          # cranium
    d = smin(d, ellipsoid(p, np.array([0, -0.1, 0.07]), np.array([0.27, 0.32, 0.33])), 0.12)  # face mass
    d = smin(d, ellipsoid(p, np.array([0, -0.36, 0.2]), np.array([0.13, 0.11, 0.14])), 0.1)  # chin
    for sx in (-1, 1):
        d = smin(d, ellipsoid(p, np.array([0.17 * sx, -0.02, 0.24]), np.array([0.1, 0.08, 0.1])), 0.08)  # cheekbones
        d = smin(d, capsule(p, (0.27 * sx, -0.1, -0.04), (0.09 * sx, -0.37, 0.2), 0.06), 0.1)  # jawline
    d = smin(d, capsule(p, (-0.16, 0.14, 0.35), (0.16, 0.14, 0.35), 0.062), 0.07)      # brow
    d = smin(d, capsule(p, (0, 0.12, 0.41), (0, -0.06, 0.54), 0.045), 0.05)            # nose bridge
    d = smin(d, sphere(p, np.array([0, -0.075, 0.53]), 0.062), 0.04)                   # nose tip
    for sx in (-1, 1):
        d = smin(d, sphere(p, np.array([0.05 * sx, -0.1, 0.46]), 0.045), 0.03)         # nostrils
    d = smin(d, capsule(p, (-0.08, -0.19, 0.43), (0.08, -0.19, 0.43), 0.038), 0.04)    # upper lip
    d = smin(d, capsule(p, (-0.07, -0.255, 0.41), (0.07, -0.255, 0.41), 0.036), 0.04)  # lower lip
    for sx in (-1, 1):  # eye sockets, then the eyeballs back in
        d = smax(d, -sphere(p, np.array([0.12 * sx, 0.05, 0.42]), 0.082), 0.05)
        d = smin(d, sphere(p, np.array([0.12 * sx, 0.05, 0.33]), 0.07), 0.02)
        d = smin(d, ellipsoid(p, np.array([0.335 * sx, 0.02, -0.03]), np.array([0.045, 0.11, 0.075])), 0.04)  # ears
    return d


def body_sdf(p):
    d = capsule(p, (0, 0.1, -0.08), (0, -0.62, -0.02), 0.155)                         # neck
    d = smin(d, ellipsoid(p, np.array([0, -0.8, -0.06]), np.array([0.8, 0.26, 0.3])), 0.22)  # shoulders
    d = smin(d, ellipsoid(p, np.array([0, -1.08, 0.02]), np.array([0.62, 0.42, 0.32])), 0.15)  # chest
    return smax(d, -1.25 - p[:, 1], 0.06)                                               # cut the bust


class Head:
    tmax = 7.5  # the camera is 5.2 from the bust; nothing lies beyond
    link_dist = 0.06

    def __init__(self, n_frames=72, fps=15, rows=45, cols=60):
        self.n_frames, self.fps = n_frames, fps
        self.rows, self.cols = rows, cols
        self.n_slots = 380
        self.head_pos = np.array([0.0, 0.3, 0.0])

    # ── animation ──────────────────────────────────────────────────────────
    def pose(self, frame):
        ph = TAU * frame / self.n_frames
        yaw = math.radians(-60 + 24 * math.sin(ph))
        pitch = math.radians(4 * math.sin(2 * ph + 0.6) - 4)
        return rot_y(yaw) @ rot_x(pitch), rot_y(yaw * 0.35)

    def camera(self, frame):
        self.frame = frame
        self.R_head, self.R_body = self.pose(frame)
        tgt = np.array([0.42, 0.02, 0.0])
        el = math.radians(5)
        eye = tgt + 5.2 * np.array([0.0, math.sin(el), math.cos(el)])
        self.cam = E.Camera(eye, tgt, fov_deg=26)
        return self.cam

    def to_head(self, p):
        return (p - self.head_pos) @ self.R_head  # world -> head local

    # ── geometry ───────────────────────────────────────────────────────────
    def sdf(self, p):
        # Far from the bust a cheap bound (a sphere round the head, a capsule
        # down the body) is distance enough; only points near the surface pay
        # for the full sculpt.
        bound = np.minimum(sphere(p, self.head_pos + np.array([0, 0.0, 0.05]), 0.72),
                           capsule(p, (0, -0.2, 0), (0, -1.2, 0), 0.95))
        d = bound.copy()
        near = bound < 0.08
        if near.any():
            q = p[near]
            d[near] = smin(head_sdf(self.to_head(q)), body_sdf(q @ self.R_body), 0.12)
        return d

    def dissolve(self, hl, frame):
        """How far a head-local point has come apart: 0 = intact, 1 = gone.
        Strongest at the back and crown; the edge crawls with noise."""
        back = -hl[:, 2] * 0.95 + hl[:, 1] * 0.3
        ph = TAU * frame / self.n_frames
        drift = np.array([math.cos(ph), math.sin(ph), 0.0]) * 0.9
        n = value_noise(hl * 5.5 + drift + 10.0, 3)
        return smooth(-0.02, 0.38, back + (n - 0.5) * 0.5)

    def surface(self, p, n, rd):
        hl = self.to_head(p)
        bl = p @ self.R_body
        dh, db = head_sdf(hl), body_sdf(bl)
        on_head = dh <= db + 0.02
        light = E._norm(np.array([-0.75, 0.42, 0.62]))
        lam = np.clip(n @ light, 0, 1)
        # The torso turns away from the light toward its far shoulder.
        lam = np.where(on_head, lam, lam * (0.35 + 0.65 * smooth(0.55, -0.45, bl[:, 0])))
        # Ambient occlusion from the distance field: sockets, under the nose
        # and jaw, the neck in the head's shadow.
        ao = np.ones(len(p))
        for i, h in enumerate((0.03, 0.06, 0.1, 0.16)):
            ao -= (h - self.sdf(p + n * h)) * (1.6 / 2 ** i)
        ao = np.clip(ao, 0, 1)
        lam = (0.12 + 0.88 * lam) * ao
        rim = np.clip(1 - np.abs((n * -rd).sum(-1)), 0, 1)
        part = np.where(on_head, PART_SKIN, PART_BODY)
        part = np.where(on_head & (lam < 0.2), PART_SHADOW, part)
        diss = np.where(on_head, self.dissolve(hl, self.frame), 0.0)
        # The bust fades out toward its cut.
        fade = smooth(-0.45, -1.25, bl[:, 1])
        return {"part": part.astype(int), "shade": lam, "rim": rim ** 2,
                "diss": diss, "fade": np.where(on_head, 0.0, fade)}

    # ── look ───────────────────────────────────────────────────────────────
    def style(self, cells, frame):
        N = self.n_frames
        shape = cells.cov.shape
        filled = cells.cov >= 0.34
        n1 = E.boil(frame, N, shape, 1)
        n2 = E.boil(frame, N, shape, 2)
        n3 = E.boil(frame, N, shape, 3, holds=(2, 3))
        shade, part = cells.shade, cells.part

        # Coming apart: cells drop out, and what's left near the edge thins
        # to fragments.
        gone = filled & (cells.diss > 0.25 + 0.65 * n3)
        gone |= filled & (cells.fade > 0.15 + 0.85 * n1)
        body = filled & ~gone
        frag = body & (cells.diss > 0.15)

        glyph = np.full(shape, -1)
        color = np.zeros(shape + (3,), np.uint8)

        torso = body & (part == PART_BODY)
        lit = body & (shade > 0.5)
        mid = body & ~lit & (shade > 0.3)
        dark = body & ~lit & ~mid & (shade > 0.13)

        # The head carries the word; the torso is a quieter lattice that
        # only spells where the light catches it.
        letters = (lit & ~torso & (n1 < 0.93)) | (lit & torso & (n1 < 0.3)) | (mid & ~torso & (n1 < 0.18))
        letters &= ~frag
        glyph = np.where(letters, E.word_stream(letters, STREAM, frame, N, salt=4), glyph)
        lattice = (lit | mid) & ~letters
        glyph = np.where(lattice, np.where(n2 < 0.6, gid("+"), gid("·")), glyph)
        glyph = np.where(lattice & torso & (shade < 0.5), np.where(n2 < 0.3, gid("+"), gid("·")), glyph)
        glyph = np.where(dark, np.where(n2 < 0.25, gid(":"), np.where(n2 < 0.8, gid("·"), -1)), glyph)
        glyph = np.where(frag & (glyph >= 0), np.where(n2 < 0.5, gid("+"), np.where(n2 < 0.8, gid("·"), gid("×"))), glyph)

        side = cells.part
        color[body] = C["cyan"]
        color[body & ((side == PART_SHADOW) | (shade < 0.3))] = C["magenta"]
        color[torso & (shade < 0.42)] = C["magenta"]
        hot = body & (shade > 0.88) & (n1 > 0.55)
        color[hot] = C["white"]
        color[frag & (n2 > 0.55)] = C["green"]
        color[body & (n2 > 0.97)] = C["green"]
        return glyph, color

    def decorate(self, cells, glyph, color, frame):
        glyph, color = E.outlines(cells, glyph, color, frame, self.n_frames,
                                  colors=[C["green"], C["magenta"], C["cyan"]],
                                  weights=[0.5, 0.38, 0.12], p_line=0.5)
        anchors = []
        for local in ([0, -0.08, 0.54], [0, -0.4, 0.27]):  # nose tip, chin
            w = np.asarray(local) @ self.R_head.T + self.head_pos
            anchors.append(E.to_cell(self.cam, w, self.rows, self.cols))
        anchors.append(E.to_cell(self.cam, np.array([0.7, -1.0, 0.1]) @ self.R_body.T, self.rows, self.cols))
        return E.markers(glyph, color, anchors[:1] + anchors[2:], frame, self.n_frames, extra=list(WORD))

    # ── particles ──────────────────────────────────────────────────────────
    def emit(self, rng, birth):
        """A point on the dissolving part of the skull at the time of birth."""
        R_head, _ = self.pose(birth)
        for _ in range(12):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            if -d[2] * 0.95 + d[1] * 0.3 > 0.2:
                break
        local = np.array([0, 0.16, -0.06]) + d * np.array([0.34, 0.41, 0.44])
        return local @ R_head.T + self.head_pos, d @ R_head.T

    def particles(self, frame):
        N, fps = self.n_frames, self.fps
        out = []
        wind = np.array([0.2, 0.1, -0.04])
        for i in range(self.n_slots):
            burst = i >= self.n_slots - 140  # short-lived crumbs right at the edge
            age, period, seed = E.particle_clock(i, frame, N, periods=(12, 18) if burst else (24, 36, 72))
            rng = np.random.default_rng(seed)
            birth = (frame - age) % N
            p0, nrm = self.emit(rng, birth)
            a = age / fps
            lf = age / period
            v = nrm * rng.uniform(0.05, 0.25) + rng.normal(0, 0.05, 3)
            rise = rng.uniform(0.05, 0.22)
            p = p0 + v * a + wind * a * a * rng.uniform(0.4, 1.2)
            p[1] += 0.5 * rise * a * a
            wa, wf, wp = rng.uniform(0.03, 0.12), rng.uniform(1.5, 3.5), rng.uniform(0, TAU)
            p[0] += wa * math.sin(wf * a + wp)
            p[1] += wa * 0.6 * math.cos(wf * a * 0.7 + wp)

            turn_at = rng.uniform(0.25, 0.5)
            col = [C["green"], C["cyan"], C["magenta"]][int(rng.choice(3, p=[0.36, 0.3, 0.34]))]
            if lf < turn_at:
                ch = rng.choice(list(WORD * 3 + LETTERS))
                color = C["white"] if lf < turn_at * 0.6 else C["cyan"]
            else:
                ch = rng.choice(BITS)
                color = col
            if lf > 0.92:
                ch = "·"
            base = rng.uniform(0.35, 0.75) if burst else rng.uniform(0.4, 1.25)
            size = base * min(1.0, 0.5 + lf * 6) * (1 - 0.6 * max(0.0, (lf - 0.7) / 0.3))
            ang = rng.uniform(-40, 40) + rng.uniform(-220, 220) * a
            tumble = abs(math.cos(rng.uniform(0, TAU) + rng.uniform(-4.5, 4.5) * a))
            if burst:
                ch = rng.choice(["■", "▪", "+", "#", "·", "♥", "×"] + list(WORD))
                color = [C["white"], C["cyan"], C["magenta"], C["green"]][int(rng.choice(4, p=[0.3, 0.3, 0.22, 0.18]))]
            out.append(E.Particle(p, ch, size, ang, max(0.18, tumble), color,
                                  link=(not burst and lf >= turn_at and lf < 0.9 and rng.random() < 0.25)))
        return out

    def link_color(self, a, b):
        return a.color if a.color != C["magenta"] else C["green"]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--name", default="head")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--scale", type=int, default=3, help="screen pixels per font pixel")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--preview", help="write a contact sheet here")
    ap.add_argument("--jobs", type=int, help="worker processes (default: one per core)")
    args = ap.parse_args()

    scene = Head(n_frames=args.frames, fps=args.fps)
    mp4 = E.render(scene, os.path.join(args.out, args.name), scene.rows, scene.cols,
                   args.scale, args.fps, preview=args.preview, gif=args.gif, jobs=args.jobs)
    print(mp4)


if __name__ == "__main__":
    main()
