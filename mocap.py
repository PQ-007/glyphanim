"""BVH motion capture: parse, forward kinematics, and cutting a seamless loop.

Positions come out in metres, y up (CMU's BVH units are ~5.6 cm).
"""

import math
import os
import urllib.request

import numpy as np

UNIT = 0.056


class Skeleton:
    def __init__(self, names, parents, offsets, channels, ends, motion, frame_time):
        self.names, self.parents = names, parents
        self.offsets, self.channels, self.ends = offsets, channels, ends
        self.motion, self.frame_time = motion, frame_time
        self.index = {n: i for i, n in enumerate(names)}


def load_bvh(path):
    toks = open(path).read().split()
    i = 0
    names, parents, offsets, channels, ends = [], [], [], [], {}
    stack = []
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            names.append(toks[i + 1])
            parents.append(stack[-1] if stack else -1)
            i += 2
        elif t == "End":
            # An end site: remember its offset on the joint it hangs from.
            j = len(names) - 1
            k = toks.index("OFFSET", i)
            ends[j] = np.array(list(map(float, toks[k + 1:k + 4])))
            i = toks.index("}", k) + 1
        elif t == "{":
            stack.append(len(names) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets.append(np.array(list(map(float, toks[i + 1:i + 4]))))
            i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1])
            channels.append(toks[i + 2:i + 2 + n])
            i += 2 + n
        else:
            i += 1
    nframes = int(toks[toks.index("Frames:") + 1])
    ft = float(toks[toks.index("Time:") + 1])
    start = toks.index("Time:") + 2
    vals = np.array(toks[start:], float)
    motion = vals.reshape(nframes, -1)
    return Skeleton(names, parents, offsets, channels, ends, motion, ft)


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def forward(sk):
    """World positions (frames, joints, 3) plus end sites (frames, ends, 3)."""
    F = sk.motion.shape[0]
    J = len(sk.names)
    pos = np.zeros((F, J, 3))
    rot = np.zeros((F, J, 3, 3))
    col = 0
    for j in range(J):
        chans = sk.channels[j]
        R = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        t = np.zeros((F, 3))
        for ch in chans:
            v = sk.motion[:, col]
            col += 1
            if ch.endswith("position"):
                t[:, "XYZ".index(ch[0])] = v
            else:
                R = R @ _rot(ch[0], v)
        p = sk.parents[j]
        if p < 0:
            pos[:, j] = sk.offsets[j] + t
            rot[:, j] = R
        else:
            pos[:, j] = pos[:, p] + np.einsum("fij,j->fi", rot[:, p], sk.offsets[j])
            rot[:, j] = rot[:, p] @ R
    end_ids = sorted(sk.ends)
    ends = np.stack([pos[:, j] + np.einsum("fij,j->fi", rot[:, j], sk.ends[j]) for j in end_ids], 1)
    return pos * UNIT, {sk.names[j]: ends[:, k] * UNIT for k, j in enumerate(end_ids)}


def resample(x, src_dt, dst_dt):
    """Linear resample along axis 0."""
    n = x.shape[0]
    t_src = np.arange(n) * src_dt
    t_dst = np.arange(0, t_src[-1], dst_dt)
    i = np.clip((t_dst / src_dt).astype(int), 0, n - 2)
    f = (t_dst / src_dt - i).reshape(-1, *([1] * (x.ndim - 1)))
    return x[i] * (1 - f) + x[i + 1] * f


def best_loop(pos, root, extremities, lengths, fps, skip=0, tail=0, liveliness=0.12):
    """Pick (cost, start, length) for a loop. A good loop's last pose meets its
    first (pose relative to the root, plus root velocity, in metres), but the
    easiest loops are the ones where nothing happens, so the score also pays
    for how fast the hands, feet and head move inside the window (m/s)."""
    rel = pos - pos[:, root:root + 1]
    vel = np.gradient(pos[:, root], axis=0)
    speed = np.linalg.norm(np.gradient(pos[:, extremities], axis=0), axis=-1).mean(-1) * fps
    cs = np.concatenate([[0.0], np.cumsum(speed)])
    n = len(pos)
    best = None
    for L in lengths:
        m = n - skip - L - tail  # `tail` frames past the cut feed make_loop's blend
        if m <= 0:
            continue
        s = np.arange(m) + skip
        seam = np.sqrt(((rel[s] - rel[s + L]) ** 2).sum(-1)).mean(-1)
        seam += 3 * np.sqrt(((vel[s] - vel[s + L]) ** 2).sum(-1))
        energy = (cs[s + L] - cs[s]) / L
        score = seam - liveliness * energy
        k = int(np.argmin(score))
        if best is None or score[k] < best[0]:
            best = (float(score[k]), int(s[k]), L, float(seam[k]), float(energy[k]))
    if best is None:
        raise ValueError("clip too short for any loop length")
    return best


def make_loop(pos, start, length, blend):
    """Cut [start, start+length) and blend its tail into its head so frame
    length-1 runs straight into frame 0. Horizontal root drift is removed so
    the dancer ends where it began."""
    seg = pos[start:start + length + blend].copy()
    drift = seg[length] - seg[0]
    drift = drift[..., [0, 2]].mean(0)  # mean horizontal drift over joints
    ramp = (np.arange(len(seg)) / length)[:, None, None]
    seg[..., 0] -= ramp[..., 0] * drift[0]
    seg[..., 2] -= ramp[..., 0] * drift[1]
    out = seg[:length].copy()
    # The `blend` frames after the cut are the natural continuation of the
    # last frames; fade the opening frames from that continuation into the
    # real ones so the seam carries the motion through.
    for k in range(blend):
        w = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / (blend + 1))
        out[k] = seg[length + k] * (1 - w) + seg[k] * w
    return out


# ── the CMU library ──────────────────────────────────────────────────────────

HERE = os.path.dirname(os.path.abspath(__file__))
MOTIONS = os.path.join(HERE, "motions")
CACHE = os.path.join(MOTIONS, "cache")          # downloads; not committed
MIRROR = "https://raw.githubusercontent.com/meshula/cmu-mocap/master"


def fetch(url, path):
    """Download `url` to `path` once; later calls reuse the file."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "glyphanim"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


def motion_file(clip):
    """Path to CMU clip `clip` (e.g. "15_11"): motions/<clip>.bvh if it is in
    the repo, else motions/cache/<clip>.bvh, downloaded on first use."""
    local = os.path.join(MOTIONS, f"{clip}.bvh")
    if os.path.exists(local):
        return local
    subject = int(clip.split("_")[0])
    return fetch(f"{MIRROR}/data/{subject:03d}/{clip}.bvh", os.path.join(CACHE, f"{clip}.bvh"))
