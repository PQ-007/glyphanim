"""Prompt -> glyph GIF.

Describe a motion in plain words; the closest clip in the CMU motion-capture
library (about 2,500 clips, each with a one-line description) is fetched and
played by a figure drawn in small glyphs, its body filled with your word.

    python3 make.py "someone doing a cartwheel" --word ДУГУЙ --gif
    python3 make.py "drunk walk, side view" --list          # see the matches
    python3 make.py "boxing" --pick 2 --size big --gif      # 3rd match, big serif glyphs

Put the word in quotes inside the prompt instead of --word if you like:
    python3 make.py 'a ballet leap "ЧӨЛӨӨ"' --gif

Views: say "side view"/"profile", "from behind"/"back view" or "front", or
pass --yaw degrees. Sizes: fine (180x135 cells), medium (90x67, default),
big (54x54 bold serif).
"""

import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from mocap import CACHE, MIRROR, fetch, motion_file  # noqa: E402

INDEX_URL = MIRROR + "/cmu-mocap-index-text.txt"

SIZES = {  # glyph preset, cols, rows, scale, rays per cell side
    "fine": ("small", 180, 135, 1, 2),
    "medium": ("small", 90, 67, 2, 3),
    "big": ("big", 54, 54, 2, 3),
}
SCHEMES = {
    "neon": ("magenta", "white", "cyan", "green"),     # torso, head, left, right
    "magenta": ("magenta", "white", "magenta", "magenta"),
    "cyan": ("cyan", "white", "cyan", "cyan"),
    "green": ("green", "white", "green", "green"),
    "white": ("white", "white", "white", "white"),
}
STOP = set("a an the of on in at to and or with for from into onto his her their its my your "
           "someone somebody person people man woman guy girl boy figure body doing does do is are "
           "while who that this some very slow slowly fast quickly like view side profile behind "
           "back front camera".split())
SYNONYMS = {
    "running": "run", "jogging": "jog", "dancing": "dance", "punch": "box", "punching": "box",
    "fight": "box", "fighting": "box", "boxer": "box", "leap": "jump", "leaping": "jump",
    "hopping": "hop", "jumping": "jump", "walking": "walk", "swimming": "swim",
    "sitting": "sit", "climbing": "climb", "kicking": "kick", "throwing": "throw",
    "drunken": "drunk", "pushing": "push", "pulling": "pull", "lifting": "lift",
    "carrying": "carry", "sweeping": "sweep", "washing": "wash", "waving": "wave",
    "falling": "fall", "crawling": "crawl", "rolling": "roll", "spinning": "spin",
    "turning": "turn", "skipping": "skip", "marching": "march", "sneaking": "sneak",
    "stretching": "stretch", "balancing": "balance", "backflip": "flip", "somersault": "flip",
    "karate": "martial", "kungfu": "martial", "breakdance": "break", "ballerina": "ballet",
}


# ── the library ──────────────────────────────────────────────────────────────

def load_index():
    path = fetch(INDEX_URL, os.path.join(CACHE, "cmu-index.txt"))
    clips, subject = [], ""
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"Subject #(\d+)\s*\((.*)\)", line.strip())
        if m:
            subject = m.group(2)
            continue
        m = re.match(r"^(\d+_\d+)\s+(.+)$", line.strip())
        if m and "unknown" not in m.group(2).lower():
            clips.append((m.group(1), m.group(2).strip(), subject))
    return clips


def stem(w):
    w = SYNONYMS.get(w, w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return SYNONYMS.get(w, w)


def words(text):
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2]


def matches(a, b):
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def search(prompt, clips):
    want = words(prompt)
    if not want:
        raise SystemExit("describe a motion, e.g. 'a cartwheel' or 'drunk walk'")
    ranked = []
    for cid, desc, subject in clips:
        dw, sw = words(desc), words(subject)
        hit = sum(1.0 for w in want if any(matches(w, d) for d in dw))
        hit += sum(0.4 for w in want if any(matches(w, d) for d in sw))
        if hit:
            subj = int(cid.split("_")[0])
            ranked.append((hit / (1 + 0.06 * len(dw)) + 0.0015 * subj, cid, desc, subject))
    ranked.sort(reverse=True)
    return ranked


def bvh_path(cid):
    return motion_file(cid)


# ── the piece ────────────────────────────────────────────────────────────────

import engine as E  # noqa: E402
import font  # noqa: E402
from engine import PALETTE as C  # noqa: E402
from figure import Body, FigureScene, Material, Motion  # noqa: E402


class Prompted(FigureScene):
    """One mocap figure, filled with a word, framed over its whole loop."""

    def __init__(self, bvh, word, scheme, size, yaw, markers):
        glyphs, cols, rows, scale, ss = SIZES[size]
        font.use(glyphs)
        m = Motion(bvh, fps=20, lengths=(60, 72, 84, 96), liveliness=0.15, blend=10)
        m.turn_to((0, 0, 1)).ground()
        hips = m["Hips"][:, [0, 2]]
        if np.ptp(hips, axis=0).max() > 0.45:  # it travels: keep it in place, treadmill-style
            m.treadmill()
        self.m, self.n_frames, self.fps = m, m.n, m.fps
        self.rows, self.cols, self.ss, self.scale = rows, cols, ss, scale
        self.body = Body(m.j, parts=(0, 1, 2, 3))
        self.bodies = [self.body]
        toks = list(word) + ["■"]
        self.materials = {k: Material(C[c], toks, hot=0.08 if k == 0 else 0.0)
                          for k, c in enumerate(SCHEMES[scheme])}
        P = m.P.reshape(-1, 3)
        lo, hi = P.min(0), P.max(0)
        self.center = (lo + hi) / 2
        aspect = (cols * font.CELL_W) / (rows * font.CELL_H)
        span = max(hi[1] - lo[1], max(hi[0] - lo[0], hi[2] - lo[2]) / aspect)
        self.half = span * 0.54 + 0.14
        self.yaw, self.show_markers = yaw, markers

    def update(self, frame):
        self.X = self.m.P[frame % self.n_frames]
        self.body.pose(self.X)

    def frame_camera(self, frame):
        return self.fixed_camera(self.center, self.half, el_deg=8, fov=26, yaw_deg=self.yaw)

    def decorate(self, cells, glyph, color, frame):
        glyph, color = super().decorate(cells, glyph, color, frame)
        if self.show_markers:
            rows, cols = glyph.shape
            anchors = [E.to_cell(self.cam, self.X[self.m.j[n]], rows, cols) for n in ("LeftHand", "RightHand")]
            glyph, color = E.markers(glyph, color, anchors, frame, self.n_frames)
        return glyph, color


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--word", help="the word the body is made of (default: from the prompt)")
    ap.add_argument("--list", action="store_true", help="show the best matches and stop")
    ap.add_argument("--pick", type=int, default=0, help="use the Nth match instead of the best")
    ap.add_argument("--clip", help="use this CMU clip id directly, e.g. 05_20")
    ap.add_argument("--size", choices=SIZES, default="medium")
    ap.add_argument("--colors", choices=SCHEMES, default="neon")
    ap.add_argument("--yaw", type=float, help="camera angle round the figure, degrees")
    ap.add_argument("--no-markers", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--jobs", type=int)
    a = ap.parse_args()

    quoted = re.findall(r"[\"“«]([^\"”»]+)[\"”»]", a.prompt)
    text = re.sub(r"[\"“«][^\"”»]+[\"”»]", " ", a.prompt)
    low = text.lower()
    yaw = a.yaw
    if yaw is None:
        yaw = (80.0 if ("side view" in low or "profile" in low) else
               180.0 if ("from behind" in low or "back view" in low) else
               0.0 if "front" in low else 25.0)

    if a.clip:
        cid, desc = a.clip, "(chosen by id)"
    else:
        ranked = search(text, load_index())
        if not ranked:
            raise SystemExit("no clip matches that; try plainer motion words (walk, jump, dance, box, ...)")
        for i, (sc, c, d, s) in enumerate(ranked[:8]):
            print(f"  {'>' if i == a.pick else ' '} {i}  {c:7s} {d}   [{s}]")
        if a.list:
            return
        _, cid, desc, _ = ranked[min(a.pick, len(ranked) - 1)]

    word = (a.word or (quoted[0] if quoted else None) or
            (words(text)[0] if words(text) else "MOVE")).upper()
    font.use(SIZES[a.size][0])
    keep = [ch for ch in word if ch in font.INDEX]
    if len(keep) < len(word.replace(" ", "")):
        print(f"  note: dropped characters the font lacks from {word!r}")
    word = "".join(keep) or "MOVE"

    try:
        bvh = bvh_path(cid)
    except Exception as e:
        raise SystemExit(f"could not fetch {cid}: {e}  (try --pick 1)")
    print(f"  clip {cid}: {desc}   word {word}   size {a.size}")
    scene = Prompted(bvh, word, a.colors, a.size, yaw, not a.no_markers)
    scale = scene.scale
    name = a.name or re.sub(r"[^\w]+", "-", f"{cid}-{word}".lower()).strip("-")
    print(f"  {scene.n_frames} frames @ {scene.fps} fps, loop seam {scene.m.seam:.3f} m")
    mp4 = E.render(scene, os.path.join(a.out, name), scene.rows, scene.cols, scale, scene.fps,
                   gif=a.gif, jobs=a.jobs)
    print(mp4.replace(".mp4", ".gif" if a.gif else ".mp4"))


if __name__ == "__main__":
    sys.exit(main())
