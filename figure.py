"""Mocap-driven figures and a base scene for building pieces out of them.

A `Motion` is a looped clip of joint positions (frames, joints, 3), in metres,
y up. A `FigureScene` draws any number of bodies (one per posed skeleton)
plus the scene's own props, and styles every part through a `Material`.
"""

import math

import numpy as np

import engine as E
import mocap
from engine import PALETTE as C
from font import gid

TAU = 2 * math.pi
EXTREMITIES = ("LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head")


# ── motion ───────────────────────────────────────────────────────────────────

class Motion:
    def __init__(self, path, fps=20, lengths=(60, 72, 84, 96), skip=0.7,
                 liveliness=0.12, blend=10, window=None):
        sk = mocap.load_bvh(path)
        pos, ends = mocap.forward(sk)
        names = list(sk.names) + [f"{n}.end" for n in ends]
        allp = np.concatenate([pos] + [e[:, None] for e in ends.values()], 1)
        allp = mocap.resample(allp, sk.frame_time, 1.0 / fps)
        if window:  # restrict the loop search to a time range (seconds)
            allp = allp[int(window[0] * fps):int(window[1] * fps)]
            skip = 0
        self.j = {n: i for i, n in enumerate(names)}
        ext = [self.j[n] for n in EXTREMITIES]
        if not any(len(allp) - int(skip * fps) - L - blend > 0 for L in lengths):
            skip = 0  # short clip: fall back to the longest loop it holds
            lengths = [L for L in (48, 40, 32, 24) if len(allp) - L - blend > 0][:1] or [len(allp) - blend - 1]
        _, start, L, seam, energy = mocap.best_loop(
            allp, self.j["Hips"], ext, lengths, fps, int(skip * fps), tail=blend, liveliness=liveliness)
        hips = self.j["Hips"]
        self.drift = allp[start + L, hips] - allp[start, hips]  # travel over one loop
        self.P = mocap.make_loop(allp, start, L, blend=blend)
        self.n, self.fps = L, fps
        self.seam, self.energy, self.start = seam, energy, start / fps

    def __getitem__(self, name):
        return self.P[:, self.j[name]]

    def forward_dir(self):
        """Mean facing direction (horizontal unit vector)."""
        r = self["RightUpLeg"] - self["LeftUpLeg"]
        f = np.cross(np.array([0.0, 1.0, 0.0]), r).mean(0)
        f[1] = 0
        return f / np.linalg.norm(f)

    def turn_to(self, target):
        """Rotate about the vertical so the mean facing points along `target`."""
        f = self.forward_dir()
        a = math.atan2(target[0], target[2]) - math.atan2(f[0], f[2])
        c, s = math.cos(a), math.sin(a)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        hips = self["Hips"].mean(0)
        self.P = (self.P - hips) @ R.T + hips
        return self

    def ground(self, at=(0.0, 0.0)):
        """Floor at y=0; the mean hip position over (x, z) = `at`."""
        hips = self["Hips"].mean(0)
        self.P = self.P - np.array([hips[0] - at[0], self.P[..., 1].min(), hips[2] - at[1]])
        return self

    def treadmill(self):
        """Pin the hips horizontally: the figure moves in place, its feet
        sliding back the way a treadmill would carry them."""
        hips = self["Hips"]
        off = hips[:, [0, 2]] - hips[:, [0, 2]].mean(0)
        self.P[..., 0] -= off[:, None, 0]
        self.P[..., 2] -= off[:, None, 1]
        return self


# ── body ─────────────────────────────────────────────────────────────────────

TORSO, HEAD, LEFT, RIGHT = range(4)

BONES = []
for _side, _part in (("Left", LEFT), ("Right", RIGHT)):
    BONES += [
        (f"{_side}UpLeg", f"{_side}Leg", 0.078, 0.056, _part),
        (f"{_side}Leg", f"{_side}Foot", 0.052, 0.038, _part),
        (f"{_side}Foot", f"{_side}ToeBase", 0.04, 0.032, _part),
        (f"{_side}ToeBase", f"{_side}ToeBase.end", 0.032, 0.026, _part),
        (f"{_side}Arm", f"{_side}ForeArm", 0.047, 0.038, _part),
        (f"{_side}ForeArm", f"{_side}Hand", 0.037, 0.029, _part),
        (f"{_side}Hand", f"{_side}HandIndex1", 0.032, 0.022, _part),
    ]
BONES += [
    ("LeftUpLeg", "RightUpLeg", 0.095, 0.095, TORSO),
    ("Hips", "Spine", 0.105, 0.1, TORSO),
    ("Spine", "Spine1", 0.1, 0.125, TORSO),
    ("LeftArm", "RightArm", 0.068, 0.068, TORSO),
    ("Neck", "Head", 0.046, 0.048, TORSO),
    ("Head", "Head.end", 0.085, 0.098, HEAD),
]


def length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def round_cone(p, a, b, r1, r2):
    """Tapered capsule from a (radius r1) to b (radius r2), exact (iq)."""
    ba = b - a
    l2 = ba @ ba
    if l2 < 1e-10:
        return length(p - a) - max(r1, r2)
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
    return np.where(
        np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
        np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1,
                 (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def box_dist(p, c, h):
    q = np.abs(p - c) - h
    return length(np.maximum(q, 0)) + np.minimum(q.max(-1), 0)


class Body:
    """A posed skeleton as a distance field. `parts` maps the four body
    regions (TORSO, HEAD, LEFT, RIGHT) to the scene's part ids."""

    def __init__(self, j, parts=(0, 1, 2, 3), scale=1.0):
        self.bones = [(j[a], j[b], r1 * scale, r2 * scale, parts[part]) for a, b, r1, r2, part in BONES]

    def pose(self, X):
        self.X = X
        lo, hi = X.min(0) - 0.16, X.max(0) + 0.16
        self.box = ((lo + hi) / 2, (hi - lo) / 2)

    def each(self, p):
        X = self.X
        return [round_cone(p, X[a], X[b], r1, r2) for a, b, r1, r2, _ in self.bones]

    def sdf(self, p):
        d = box_dist(p, *self.box) + 0.05
        near = d < 0.1
        if near.any():
            ds = self.each(p[near])
            acc = ds[0]
            for x in ds[1:]:
                acc = smin(acc, x, 0.025)
            d[near] = acc
        return d

    def nearest_part(self, p):
        ds = np.stack(self.each(p), -1)
        k = ds.argmin(-1)
        return np.array([b[4] for b in self.bones])[k], ds.min(-1)


def two_bone_ik(S, Eb, W, T, pole):
    """Move elbow/wrist so the wrist reaches T (as far as the arm allows),
    keeping bone lengths; the elbow bends toward `pole`."""
    l1, l2 = np.linalg.norm(Eb - S), np.linalg.norm(W - Eb)
    v = T - S
    d = np.clip(np.linalg.norm(v), 1e-4, l1 + l2 - 1e-4)
    u = v / np.linalg.norm(v)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    pv = pole - (pole @ u) * u
    pv /= np.linalg.norm(pv) + 1e-9
    E2 = S + u * a + pv * h
    return E2, S + u * d


# ── base scene ───────────────────────────────────────────────────────────────

class Material:
    """How a part is drawn. `tokens` is the stream the lit and mid-lit cells
    spell, row by row, so it reads as words (`list("SOUL") + ["■"]`);
    `block` the share of lit cells drawn solid; `hot` the share of
    highlights flipped to white; `dark` the glyphs of the shadow edge."""

    def __init__(self, color, tokens, block=0.1, hot=0.0, mid=None, dark=("◆", "+", "·"),
                 text_tokens=None, anchored=False, text_color=None):
        self.color, self.tokens, self.block, self.hot = color, tokens, block, hot
        self.mid, self.dark, self.text_tokens = mid, dark, text_tokens
        # anchored: text cells spell tokens[cells.tok], a position fixed to
        # the surface, so the words travel with it.
        self.anchored, self.text_color = anchored, text_color


class FigureScene:
    rows, cols = 54, 54
    link_dist = 0.0
    density = 0.0   # added to every material's share of solid ■ cells
    backing = 0.0   # 0..1: fill body cells with this much of their colour
    light = E._norm(np.array([-0.5, 0.55, 0.65]))

    # subclasses set: n_frames, fps, materials {part: Material}, bodies [Body]
    def update(self, frame):
        """Pose bodies and props for this frame."""

    def props(self, p):
        """[(distance, part_id)] for the scene's own objects."""
        return []

    def prop_surface(self, p, part, n):
        """Extra per-hit data for props, e.g. {'text': 0/1}."""
        return {}

    def frame_camera(self, frame):
        raise NotImplementedError

    def camera(self, frame):
        self.frame = frame
        self.update(frame)
        self.cam = self.frame_camera(frame)
        return self.cam

    def sdf(self, p):
        d = np.full(len(p), np.inf)
        for b in self.bodies:
            d = np.minimum(d, b.sdf(p))
        for pd, _ in self.props(p):
            d = np.minimum(d, pd)
        return d

    def surface(self, p, n, rd):
        best = np.full(len(p), np.inf)
        part = np.zeros(len(p), int)
        for b in self.bodies:
            bp, bd = b.nearest_part(p)
            take = bd < best
            best, part = np.where(take, bd, best), np.where(take, bp, part)
        for pd, pid in self.props(p):
            take = pd < best
            best, part = np.where(take, pd, best), np.where(take, pid, part)
        lam = 0.15 + 0.85 * np.clip(n @ self.light, 0, 1)
        out = {"part": part, "shade": lam, "text": np.zeros(len(p)), "tok": np.zeros(len(p))}
        for k, v in self.prop_surface(p, part, n).items():
            out[k] = v
        return out

    def style(self, cells, frame):
        N = self.n_frames
        shape = cells.cov.shape
        filled = cells.cov >= 0.3
        n1 = E.boil(frame, N, shape, 1)
        n2 = E.boil(frame, N, shape, 2)
        glyph = np.full(shape, -1)
        color = np.zeros(shape + (3,), np.uint8)
        back = np.zeros(shape + (3,), np.uint8) if self.backing else None
        for pid, m in self.materials.items():
            on = filled & (cells.part == pid)
            if not on.any():
                continue
            lit = on & (cells.shade > 0.55)
            mid = on & ~lit & (cells.shade > 0.3)
            dark = on & ~lit & ~mid
            txt = np.zeros(shape, bool)
            if m.text_tokens is not None:
                txt = on & (cells.text >= 0.4)
                if m.anchored:
                    ids = np.asarray([gid(t) for t in m.text_tokens])
                    glyph = np.where(txt, ids[np.round(cells.tok).astype(int) % len(ids)], glyph)
                else:
                    glyph = np.where(txt, E.word_stream(txt, m.text_tokens, frame, N, salt=pid * 7 + 9), glyph)
                lit, mid, dark = lit & ~txt, mid & ~txt, dark & ~txt
            block = lit & (n1 < m.block + self.density)
            letters = (lit | mid) & ~block
            if m.mid is not None:  # optional: mid-lit cells as one plain glyph
                letters = (lit & ~block) | (mid & (n1 < 0.6))
                glyph = np.where(mid & ~letters, gid(m.mid), glyph)
            glyph = np.where(block, gid("■"), glyph)
            glyph = np.where(letters, E.word_stream(letters, m.tokens, frame, N, salt=pid * 7 + 4,
                                                    jitter=0.03), glyph)
            d0, d1, d2 = (gid(x) for x in m.dark)
            k0, k1 = 0.5 + self.density, 0.85 + self.density / 2   # denser: more d0
            glyph = np.where(dark, np.where(n2 < k0, d0, np.where(n2 < k1, d1, d2)), glyph)
            color[on] = m.color
            if back is not None:
                back[on] = (np.asarray(m.color) * self.backing * np.where(dark[on], 0.6, 1.0)[:, None]).astype(np.uint8)
            if m.text_color is not None:
                color[txt] = m.text_color
            if m.hot:
                color[on & (cells.shade > 0.8) & (n2 > 1 - m.hot)] = C["white"]
        self.back = back
        return glyph, color

    def decorate(self, cells, glyph, color, frame):
        return E.outlines(cells, glyph, color, frame, self.n_frames,
                          colors=[C["green"], C["magenta"], C["cyan"]],
                          weights=[0.45, 0.4, 0.15], p_line=0.14, p_ghost=0.04, p_inner=0.35)

    def particles(self, frame):
        return []

    def link_color(self, a, b):
        return a.color

    def trail(self, motion, joint, frame, frames, offset=(0, 0, 0), step=1):
        """The path `joint` took over the last `frames` frames (oldest
        first), as a polyline for a ribbon. Loop-safe: the motion loops."""
        idx = [(frame - k) % motion.n for k in range(frames, -1, -step)]
        return motion.P[idx, motion.j[joint]] + np.asarray(offset, float)

    def fixed_camera(self, center, half, el_deg=7, fov=24, yaw_deg=0.0):
        el, yaw = math.radians(el_deg), math.radians(yaw_deg)
        dist = half / math.tan(math.radians(fov / 2))
        eye = center + dist * np.array([math.sin(yaw) * math.cos(el), math.sin(el), math.cos(yaw) * math.cos(el)])
        self.tmax = dist + 4.0
        return E.Camera(eye, center, fov_deg=fov)


def reticle(glyph, color, rc, col=C["white"], size=1):
    """Tracking corners around cell `rc`."""
    rows, cols = glyph.shape
    r0, c0 = rc
    for (dr, dc), g in zip(((-size, -size), (-size, size), (size, -size), (size, size)), "⌜⌝⌞⌟"):
        r, c = r0 + dr, c0 + dc
        if 0 <= r < rows and 0 <= c < cols:
            glyph[r, c] = gid(g)
            color[r, c] = col
    return glyph, color


def run(scene_cls, describe=""):
    """Shared CLI for the idea pieces."""
    import argparse
    import os
    ap = argparse.ArgumentParser(description=describe)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--name", default=scene_cls.__name__.lower())
    ap.add_argument("--scale", type=int, default=1080 // (scene_cls.cols * E.F.CELL_W))
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--preview")
    ap.add_argument("--jobs", type=int)
    args = ap.parse_args()
    scene = scene_cls()
    print(f"  {scene_cls.__name__}: {scene.n_frames} frames @ {scene.fps} fps")
    mp4 = E.render(scene, os.path.join(args.out, args.name), scene.rows, scene.cols,
                   args.scale, scene.fps, preview=args.preview, gif=args.gif, jobs=args.jobs)
    print(mp4)
