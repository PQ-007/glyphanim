"""Sisyphus: process. A figure leans into a boulder of ҮР ДҮН (result) and
pushes it up an endless slope. The ground under its feet spells ҮЙЛ ЯВЦ
(process) and slides back as it walks. The boulder never arrives; the loop
is the point.

For "Үр дүн VS Үйл явц".

    python3 sisyphus.py [--gif]
"""

import math
import os

import numpy as np

import engine as E
from engine import PALETTE as C
from mocap import motion_file
from figure import (TAU, Body, FigureScene, Material, Motion, length, run, two_bone_ik)

HERE = os.path.dirname(os.path.abspath(__file__))
SLOPE = math.radians(17)
LEAN = math.radians(32)
SYMMETRY = 3  # the boulder's lettering repeats this many times around
P_BOULDER, P_GROUND = 6, 7
GROUND_TOKENS = list("ҮЙЛ ЯВЦ ")
UPPER = ("LowerBack", "Spine", "Spine1", "Neck", "Neck1", "Head", "Head.end",
         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftFingerBase", "LeftHandIndex1",
         "LeftHandIndex1.end", "LThumb", "LThumb.end",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightFingerBase", "RightHandIndex1",
         "RightHandIndex1.end", "RThumb", "RThumb.end")
HAND = {"Left": ("LeftFingerBase", "LeftHandIndex1", "LeftHandIndex1.end", "LThumb", "LThumb.end"),
        "Right": ("RightFingerBase", "RightHandIndex1", "RightHandIndex1.end", "RThumb", "RThumb.end")}


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Sisyphus(FigureScene):
    def __init__(self):
        m = Motion(motion_file("17_08"), fps=20,
                   lengths=(36, 42, 48, 54, 60), liveliness=0.0)
        m.turn_to((1, 0, 0)).ground().treadmill()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        T = m.n / m.fps
        d = float(np.hypot(m.drift[0], m.drift[2]))  # ground travelled per loop
        self.travel = d
        # The boulder turns 1/SYMMETRY of a revolution per loop, which its
        # lettering can't tell from none; the ground's words repeat a whole
        # number of times along the distance walked.
        self.R = d * SYMMETRY / TAU
        reps = max(1, round(d / (len(GROUND_TOKENS) * 0.055)))
        self.tok_w = d / (reps * len(GROUND_TOKENS))
        self.speed = d / T

        j = m.j
        self.up = [j[n] for n in UPPER if n in j]
        self.hips = m["Hips"].mean(0)
        self.P = np.stack([self.pose_frame(f) for f in range(m.n)])
        self.body = Body(j, parts=(0, 1, 2, 3))
        self.bodies = [self.body]
        self.materials = {
            0: Material(C["cyan"], list("ТҮЛХ") + ["■"], hot=0.1),
            1: Material(C["white"], list("ТҮЛХ") + ["■"]),
            2: Material(C["magenta"], list("ТҮЛХ") + ["■"]),
            3: Material(C["magenta"], list("ТҮЛХ") + ["■"]),
            P_BOULDER: Material(C["green"], list("ДАХИН") + ["■"], block=0.15,
                                text_tokens=list("ҮР ДҮН "), anchored=True, text_color=C["white"]),
            P_GROUND: Material(C["cyan"], ["·"], block=0.0, mid="·", dark=("·", " ", " "),
                               text_tokens=GROUND_TOKENS, anchored=True),
        }
        hx = self.hips[0]
        self.center = np.array([hx + 0.62, 0.95 + 0.62 * math.tan(SLOPE), 0.0])
        self.half = 1.62
        self.n_slots = 120

    def ground_y(self, x):
        return (x - self.hips[0]) * math.tan(SLOPE)

    def boulder_center(self, f):
        hx = self.hips[0]
        cx = hx + 0.62 + self.R
        return np.array([cx, self.ground_y(cx) + self.R / math.cos(SLOPE), 0.0])

    def pose_frame(self, f):
        """Recorded walk -> leaning into the slope with hands on the boulder."""
        X = self.m.P[f].copy()
        j = self.m.j
        hips = X[j["Hips"]].copy()
        # Lift every joint onto the slope.
        X[:, 1] += (X[:, 0] - self.hips[0]) * math.tan(SLOPE)
        hips = X[j["Hips"]].copy()
        # Lean the upper body forward about the hips.
        R = rot_z(-LEAN)
        X[self.up] = (X[self.up] - hips) @ R.T + hips
        C0 = self.boulder_center(f)
        for side, zs in (("Left", 1), ("Right", -1)):
            S, Eb, W = X[j[f"{side}Arm"]], X[j[f"{side}ForeArm"]], X[j[f"{side}Hand"]]
            toward = S - C0
            toward[2] = 0
            u = toward / np.linalg.norm(toward)
            T = C0 + u * self.R
            T[2] = S[2] * 0.6 + zs * 0.04
            T[1] += 0.05
            E2, W2 = two_bone_ik(S, Eb, W, T, pole=np.array([-0.2, -1.0, zs * 0.6]))
            shift = W2 - W
            X[j[f"{side}ForeArm"]], X[j[f"{side}Hand"]] = E2, W2
            for n in HAND[side]:
                if n in j:
                    X[j[n]] += shift
        return X

    def update(self, frame):
        f = frame % self.n_frames
        self.body.pose(self.P[f])
        self.C = self.boulder_center(f)
        self.roll = -TAU / SYMMETRY * f / self.n_frames
        self.scroll = self.travel * f / self.n_frames  # ground slides back

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=4, fov=26)

    # ── props ──────────────────────────────────────────────────────────────
    def props(self, p):
        boulder = length(p - self.C) - self.R
        n = np.array([-math.sin(SLOPE), math.cos(SLOPE), 0.0])
        h = (p - np.array([self.hips[0], 0, 0])) @ n
        slab = np.maximum.reduce([np.abs(h + 0.04) - 0.04, np.abs(p[:, 2]) - 0.16,
                                  np.abs(p[:, 0] - self.center[0]) - 2.4])
        return [(boulder, P_BOULDER), (slab, P_GROUND)]

    def prop_surface(self, p, part, n):
        text = np.zeros(len(p))
        tok = np.zeros(len(p))
        on_b = part == P_BOULDER
        if on_b.any():
            q = (p[on_b] - self.C) @ rot_z(self.roll)   # into the boulder's turning frame
            ang = np.arctan2(q[:, 1], q[:, 0])
            k = (ang + math.pi) / TAU * 4 * SYMMETRY       # spokes of text on the face
            r = np.hypot(q[:, 0], q[:, 1]) / self.R
            spoke = (k - np.floor(k)) < 0.5
            text[on_b] = spoke & (r > 0.3) & (r < 0.92)
            tok[on_b] = np.floor(r * 9) + np.floor(k) * 3   # letters run outward along a spoke
        on_g = part == P_GROUND
        if on_g.any():
            along = (p[on_g, 0] - self.hips[0]) / math.cos(SLOPE) + self.scroll
            text[on_g] = (np.abs(p[on_g, 2]) < 0.1)
            tok[on_g] = np.floor(along / self.tok_w)
        return {"text": text, "tok": tok}

    # ── pebbles: bits of the result crumble back down the hill ─────────────
    def ribbons(self, frame):
        """ДАХИН ("again") round the boulder, turning with it: 1/SYMMETRY of
        a turn per loop, so the text repeats SYMMETRY times round the band."""
        r = self.R * 1.16
        th = np.linspace(0, -TAU, 121)  # clockwise, the way it rolls
        curve = self.C + np.stack([np.cos(th) * r, np.sin(th) * r, np.full_like(th, 0.0)], 1)
        out = []
        text = "ДАХИН+"
        reps = 2 * SYMMETRY  # the band turns 1/SYMMETRY = 2 text repeats per loop
        h = TAU * r / (reps * len(text)) / 0.82
        out += E.ribbon(curve, text, h * 0.9, frame, self.n_frames, C["white"], laps=2, closed=True,
                        reps=reps, colors=(C["white"], C["magenta"]))
        return out

    def particles(self, frame):
        N, fps = self.n_frames, self.fps
        out = []
        down = np.array([-math.cos(SLOPE), -math.sin(SLOPE), 0.0])
        for i in range(self.n_slots):
            age, period, seed = E.particle_clock(i, frame, N, periods=tuple(
                p for p in (6, 12, 18, 24, 36) if N % p == 0) or (N,))
            rng = np.random.default_rng(seed)
            a, lf = age / fps, age / period
            C0 = self.boulder_center(0)
            ang = rng.uniform(math.pi * 0.55, math.pi * 1.35)
            p0 = C0 + self.R * np.array([math.cos(ang), math.sin(ang), 0]) + np.array([0, 0, rng.normal(0, 0.12)])
            v = down * (self.speed * rng.uniform(0.6, 1.3)) + np.array([0, rng.uniform(0.2, 0.9), 0])
            p = p0 + v * a + np.array([0, -2.2, 0]) * a * a
            gy = self.ground_y(p[0]) + 0.02
            if p[1] < gy:  # skid along the ground
                p[1] = gy
            ch = rng.choice(list("ҮРДН") + ["■", "▪", "#", "·"])
            col = C["green"] if rng.random() < 0.6 else C["white"]
            out.append(E.Particle(p, "·" if lf > 0.8 else ch, rng.uniform(0.4, 0.9) * (1 - 0.5 * lf),
                                  rng.uniform(-300, 300) * a, max(0.25, abs(math.cos(rng.uniform(0, TAU) + 6 * a))), col))
        return out


if __name__ == "__main__":
    run(Sisyphus, __doc__)
