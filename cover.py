"""Essay covers: each idea piece rendered 16:9 in small glyphs, without
ribbons, for the fartquart cards (1920x1072 mp4 + webp poster + a GIF
preview at half size).

    python3 cover.py                 # all of them
    python3 cover.py essay_3 essay_5 # some
"""

import os
import subprocess

import numpy as np
import sys

import font

font.use("small")

import engine as E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "covers")
ROWS, COLS, SCALE = 67, 160, 2   # 6x8 cells at 2x: 1920x1072
GLOW = 0                         # bloom strength (0 = flat)
DENSITY = 0.3                    # more solid ■ cells and heavy shadow glyphs
BACKING = 0.3                    # body cells filled with 30% of their colour


def pieces():
    import more
    import reader
    import sisyphus
    import twin
    import wizard
    return {  # essay -> (scene class, zoom after auto-framing: <1 moves in)
        "essay_1": (twin.Twin, 1.0),
        "essay_2": (sisyphus.Sisyphus, 1.0),
        "essay_3": (wizard.Wizard, 1.0),
        "essay_4": (reader.Reader, 1.0),
        "essay_5": (more.More, 1.0),
    }


# Parts that run off the frame (a ground slab) and shouldn't steer framing.
SKIP = {"Sisyphus": (7,)}
# Scenes whose particles belong to the subject (not a backdrop stream).
WITH_PARTICLES = {"Reader", "Wizard"}


def bounds(scene, probes=8, rows=34, cols=80):
    """The union, over a few frames, of the screen box the subject covers:
    (u0, u1, v0, v1) in [0, 1], v down."""
    skip = SKIP.get(type(scene).__name__, ())
    box, pts = np.zeros((rows, cols), bool), []
    for f in np.linspace(0, scene.n_frames, probes, endpoint=False).astype(int):
        cam = scene.camera(f)
        cells = E.sample_cells(scene, cam, rows, cols, 2)
        box |= (cells.cov >= 0.25) & ~np.isin(cells.part, skip)
        if type(scene).__name__ in WITH_PARTICLES:
            pts.extend(p.pos for p in scene.particles(f))
    r, c = np.nonzero(box)
    u0, u1, v0, v1 = c.min() / cols, (c.max() + 1) / cols, r.min() / rows, (r.max() + 1) / rows
    if pts:  # most of the particles, not the stragglers
        aspect = cols * E.F.CELL_W / (rows * E.F.CELL_H)
        sx, sy, _ = cam.project(np.array(pts))
        u, v = sx / aspect * 0.5 + 0.5, 0.5 - sy * 0.5
        u0, u1 = min(u0, np.percentile(u, 5)), max(u1, np.percentile(u, 95))
        v0, v1 = min(v0, np.percentile(v, 5)), max(v1, np.percentile(v, 95))
    return u0, u1, v0, v1


def frame(scene, fill_h=0.8, fill_w=0.86, rounds=3):
    """Pan and zoom the scene's fixed camera until its subject sits centred
    and fills `fill_h` of the height (or `fill_w` of the width)."""
    aspect = COLS * E.F.CELL_W / (ROWS * E.F.CELL_H)
    for _ in range(rounds):
        u0, u1, v0, v1 = bounds(scene)
        cam = scene.camera(0)
        du, dv = (u0 + u1) / 2 - 0.5, (v0 + v1) / 2 - 0.5
        scene.center = scene.center + cam.rt * du * 2 * scene.half * aspect - cam.up * dv * 2 * scene.half
        scene.half *= max((v1 - v0) / fill_h, (u1 - u0) / fill_w)


def render(name, cls, zoom):
    scene = cls()
    scene.rows, scene.cols, scene.use_ribbons = ROWS, COLS, False
    frame(scene)
    scene.half *= zoom
    scene.glow, scene.density, scene.backing = GLOW, DENSITY, BACKING
    base = os.path.join(OUT, name)
    print(f"  {name}: {cls.__name__}, {scene.n_frames} frames")
    mp4 = E.render(scene, base, ROWS, COLS, SCALE, scene.fps)
    # A half-size GIF to look at before it goes anywhere.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf",
                    "scale=960:-2:flags=neighbor,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", base + ".gif"], check=True)
    return base


if __name__ == "__main__":
    want = sys.argv[1:]
    for name, (cls, zoom) in pieces().items():
        if not want or name in want:
            print(render(name, cls, zoom) + ".gif")
