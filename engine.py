"""Glyph-grid animation engine.

A scene is a signed-distance field. Each frame it is ray-marched at the
resolution of the character grid (a few rays per cell), which gives every cell
its coverage, depth, normal, lighting and material. The scene's `style` turns
that into a glyph and a colour per cell; the engine then adds contour lines,
white marker clusters and free-floating tumbling glyph particles, and writes a
seamless loop.

Everything is a pure function of the frame number modulo the loop length —
particles included — so the first and last frames meet exactly.
"""

import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from font import ATLAS, CELL_H, CELL_W, bitmap, gid

PALETTE = {
    "white": (252, 252, 252),
    "magenta": (255, 10, 132),
    "cyan": (10, 228, 245),
    "green": (12, 230, 12),
}


# ── hashing ──────────────────────────────────────────────────────────────────

def hash01(*keys):
    """Deterministic [0, 1) noise from integer keys (arrays broadcast)."""
    h = np.full(np.broadcast(*[np.asarray(k) for k in keys]).shape, 2166136261, np.uint64)
    for k in keys:
        k = np.asarray(k).astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)
        h = ((h ^ k) * np.uint64(16777619)) & np.uint64(0xFFFFFFFF)
        h ^= h >> np.uint64(15)
        h = (h * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
        h ^= h >> np.uint64(12)
        h = (h * np.uint64(0x297A2D39)) & np.uint64(0xFFFFFFFF)
        h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(1 << 24)


def boil(frame, n_frames, shape, salt, holds=(2, 3, 4, 5, 6)):
    """Per-cell noise that re-rolls every few frames, each cell on its own
    rhythm — the 'boiling' of the grid. Holds divide the loop length, so the
    pattern is periodic with it."""
    r, c = np.indices(shape)
    holds = [h for h in holds if n_frames % h == 0] or [1]
    hold = np.asarray(holds)[(hash01(r, c, salt, 7) * len(holds)).astype(int)]
    off = (hash01(r, c, salt, 11) * hold).astype(int)
    epoch = ((frame + off) // hold) % (n_frames // hold)
    return hash01(r, c, salt, epoch)


# ── camera & ray-marching ────────────────────────────────────────────────────

def _norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Camera:
    def __init__(self, eye, target, fov_deg=30.0, up=(0, 1, 0)):
        self.eye = np.asarray(eye, float)
        fw = _norm(np.asarray(target, float) - self.eye)
        rt = _norm(np.cross(fw, up))
        self.fw, self.rt, self.up = fw, rt, np.cross(rt, fw)
        self.k = math.tan(math.radians(fov_deg) / 2)

    def rays(self, sx, sy):
        d = self.fw + (sx[..., None] * self.rt + sy[..., None] * self.up) * self.k
        return _norm(d)

    def project(self, p):
        """World points -> (sx, sy) in [-1, 1] (y up) and distance along view."""
        v = np.asarray(p, float) - self.eye
        z = v @ self.fw
        return (v @ self.rt) / (z * self.k), (v @ self.up) / (z * self.k), z


def raymarch(sdf, ro, rd, tmax=20.0, steps=110, eps=6e-4):
    n = rd.shape[0]
    t = np.zeros(n)
    hit = np.zeros(n, bool)
    live = np.ones(n, bool)
    for _ in range(steps):
        idx = np.nonzero(live)[0]
        if idx.size == 0:
            break
        d = sdf(ro[idx] + rd[idx] * t[idx, None])
        close = d < eps * (1 + t[idx])
        hit[idx[close]] = True
        t[idx] += np.where(close, 0, d * 0.9)
        live[idx[close | (t[idx] > tmax)]] = False
    return t, hit


def normals(sdf, p, e=8e-4):
    ex = np.array([e, 0, 0]); ey = np.array([0, e, 0]); ez = np.array([0, 0, e])
    n = np.stack([sdf(p + ex) - sdf(p - ex),
                  sdf(p + ey) - sdf(p - ey),
                  sdf(p + ez) - sdf(p - ez)], -1)
    return _norm(n + 1e-12)


# ── grid helpers ─────────────────────────────────────────────────────────────

def dilate(m):
    p = np.pad(m, 1)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
    return out


def blur3(a):
    p = np.pad(a, 1, mode="edge")
    return sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0


def stroke_for(tx, ty):
    """Line piece closest to a tangent given in cell units (y down)."""
    ang = (np.degrees(np.arctan2(-ty, tx)) + 180.0) % 180.0  # 0 = horizontal
    out = np.full(ang.shape, gid("─"))
    out[(ang >= 22.5) & (ang < 67.5)] = gid("╱")
    out[(ang >= 67.5) & (ang < 112.5)] = gid("│")
    out[(ang >= 112.5) & (ang < 157.5)] = gid("╲")
    return out


def word_stream(mask, tokens, frame, n_frames, salt, jitter=0.14):
    """Fill `mask` cells row by row with a repeating token stream (the word
    plus its block glyphs), each row starting at its own offset and shifting
    now and then — so rows read as fragments like `RUN■#`, `N■#R`."""
    rows, cols = mask.shape
    run = np.cumsum(mask, axis=1)
    r = np.arange(rows)[:, None]
    hold = 5 if n_frames % 5 == 0 else 3
    off = (hash01(r, salt, 13) * hold).astype(int)  # rows shift on their own beats
    shift = (hash01(r, salt, ((frame + off) // hold) % (n_frames // hold)) * len(tokens)).astype(int)
    base = (hash01(r, salt, 99) * len(tokens)).astype(int)
    k = (run + base + shift) % len(tokens)
    tok = np.asarray([gid(t) for t in tokens])
    ids = tok[k]
    # Now and then a token slips: a repeat, a skip, a stray block.
    slip = boil(frame, n_frames, mask.shape, salt + 1)
    ids = np.where(slip < jitter, tok[(k + 1 + (slip * 97).astype(int) % (len(tokens) - 1)) % len(tokens)], ids)
    return np.where(mask, ids, -1)


# ── frame data ───────────────────────────────────────────────────────────────

class Cells:
    """Per-cell scene samples (rows x cols)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def sample_cells(scene, cam, rows, cols, ss):
    """Ray-march `ss x ss` rays per cell and reduce them to per-cell data."""
    H, W = rows * ss, cols * ss
    py = (np.arange(H) + 0.5) / H
    px = (np.arange(W) + 0.5) / W
    # The grid is CELL_W:CELL_H per cell; screen space is the image's aspect.
    img_w, img_h = cols * CELL_W, rows * CELL_H
    aspect = img_w / img_h
    sx = (px * 2 - 1)[None, :].repeat(H, 0) * aspect
    sy = (1 - py * 2)[:, None].repeat(W, 1)
    rd = cam.rays(sx.ravel(), sy.ravel())
    ro = np.broadcast_to(cam.eye, rd.shape)
    t, hit = raymarch(scene.sdf, ro, rd, tmax=scene.tmax)

    n = rd.shape[0]
    depth = np.full(n, np.inf)
    depth[hit] = t[hit]
    pos = ro + rd * t[:, None]
    attrs = {}
    if hit.any():
        ph = pos[hit]
        nh = normals(scene.sdf, ph)
        surf = scene.surface(ph, nh, rd[hit])
        for k, v in surf.items():
            full = np.zeros(n, v.dtype) if v.dtype != bool else np.zeros(n, bool)
            full[hit] = v
            attrs[k] = full

    def red(a):  # mean over each cell's hits
        a = a.reshape(rows, ss, cols, ss).astype(float)
        hh = hit.reshape(rows, ss, cols, ss)
        s = (a * hh).sum((1, 3))
        c = hh.sum((1, 3))
        return np.where(c > 0, s / np.maximum(c, 1), 0.0)

    cov = hit.reshape(rows, ss, cols, ss).mean((1, 3))
    d = depth.reshape(rows, ss, cols, ss)
    cell_depth = np.where(np.isfinite(d), d, np.inf).min((1, 3))
    out = dict(cov=cov, depth=cell_depth)
    part = attrs.pop("part", np.zeros(n, int)).reshape(rows, ss, cols, ss)
    hh = hit.reshape(rows, ss, cols, ss)
    nparts = int(part.max()) + 1
    counts = np.stack([((part == k) & hh).sum((1, 3)) for k in range(nparts)], -1)
    out["part"] = counts.argmax(-1)
    for k, v in attrs.items():
        out[k] = red(v)
    return Cells(**out)


# ── particles ────────────────────────────────────────────────────────────────

class Particle:
    __slots__ = ("pos", "ch", "size", "angle", "squash", "color", "depth", "link")

    def __init__(self, pos, ch, size, angle, squash, color, link=False):
        self.pos, self.ch, self.size = pos, ch, size
        self.angle, self.squash, self.color, self.link = angle, squash, color, link
        self.depth = None


def particle_clock(i, frame, n_frames, periods):
    """Loop-safe life clock for particle slot `i`: returns (age in frames,
    period, seed). Periods divide the loop, so the system repeats exactly."""
    periods = [p for p in periods if n_frames % p == 0]
    period = periods[int(hash01(i, 1) * len(periods))]
    phase = int(hash01(i, 2) * period)
    k = frame + phase
    age = k % period
    cycle = (k // period) % (n_frames // period)
    return age, period, int(hash01(i, 3, cycle) * 2**31)


def draw_particle(img, p, scale):
    bm = bitmap(p.ch)
    px = max(1, int(round(p.size * scale)))
    a = np.kron(bm.astype(np.uint8) * 255, np.ones((px, px), np.uint8))
    g = Image.fromarray(a, "L")
    if p.squash < 0.97:
        g = g.resize((max(px, int(round(g.width * p.squash))), g.height), Image.NEAREST)
    if abs(p.angle) > 0.5:
        g = g.rotate(p.angle, resample=Image.NEAREST, expand=True)
    x, y = p.pos
    img.paste(p.color, (int(x - g.width / 2), int(y - g.height / 2)), g)


# ── the frame ────────────────────────────────────────────────────────────────

def compose(glyph, color, scale):
    """Glyph ids (-1 = empty) and colours per cell -> RGB image."""
    rows, cols = glyph.shape
    bits = ATLAS[np.maximum(glyph, 0)] & (glyph >= 0)[..., None, None]
    rgb = bits[..., None] * color[:, :, None, None, :].astype(np.uint8)
    rgb = rgb.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, cols * CELL_W, 3)
    if scale > 1:
        rgb = rgb.repeat(scale, 0).repeat(scale, 1)
    return Image.fromarray(np.ascontiguousarray(rgb), "RGB")


def render_frame(scene, frame, rows, cols, scale, ss=3):
    cam = scene.camera(frame)
    cells = sample_cells(scene, cam, rows, cols, ss)
    glyph, color = scene.style(cells, frame)
    glyph, color = scene.decorate(cells, glyph, color, frame)
    img = compose(glyph, color, scale)

    W, H = img.size
    cw, ch = CELL_W * scale, CELL_H * scale
    parts = scene.particles(frame)
    if parts:
        P = np.array([p.pos for p in parts], float)
        sx, sy, z = cam.project(P)
        aspect = (cols * CELL_W) / (rows * CELL_H)
        X = (sx / aspect * 0.5 + 0.5) * W
        Y = (0.5 - sy * 0.5) * H
        keep = []
        for p, x, y, zz in zip(parts, X, Y, z):
            r, c = int(y // ch), int(x // cw)
            if 0 <= r < rows and 0 <= c < cols and zz > cells.depth[r, c] + 0.02:
                continue  # behind the body
            p.pos, p.depth = (x, y), zz
            keep.append(p)
        draw = ImageDraw.Draw(img)
        links = [p for p in keep if p.link]
        for i, a in enumerate(links):  # the network: near neighbours join up
            near = sorted(links[i + 1:], key=lambda b: (a.pos[0] - b.pos[0]) ** 2 + (a.pos[1] - b.pos[1]) ** 2)[:1]
            for b in near:
                dd = math.dist(a.pos, b.pos)
                if dd < scene.link_dist * W:
                    draw.line([a.pos, b.pos], fill=scene.link_color(a, b), width=max(1, scale - 1))
        for p in sorted(keep, key=lambda p: -p.depth):
            draw_particle(img, p, scale)
    return img


_worker = {}


def _init_worker(scene, rows, cols, scale):
    _worker.update(scene=scene, rows=rows, cols=cols, scale=scale)


def _render_bytes(frame):
    w = _worker
    return render_frame(w["scene"], frame, w["rows"], w["cols"], w["scale"]).tobytes()


def _ffmpeg_in(W, H, fps):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]


def render(scene, out_base, rows, cols, scale, fps, preview=None, gif=False, frames=None, jobs=None):
    """Render the loop and encode it. Frames are independent, so they render
    in a process pool (`jobs` workers, default one per core) and are streamed
    to ffmpeg in order as they finish."""
    n = scene.n_frames
    frames = list(frames if frames is not None else range(n))
    jobs = max(1, min(jobs or os.cpu_count() or 1, len(frames)))
    W, H = cols * CELL_W * scale, rows * CELL_H * scale
    mp4 = out_base + ".mp4"
    os.makedirs(os.path.dirname(mp4) or ".", exist_ok=True)
    sinks = [subprocess.Popen(
        _ffmpeg_in(W, H, fps) + [
            # Same budget as scripts/convert-covers.mjs, so it sits with the other covers.
            "-c:v", "libx264", "-crf", "22", "-preset", "slow", "-tune", "animation",
            "-maxrate", "2000k", "-bufsize", "4000k",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", mp4],
        stdin=subprocess.PIPE)]
    if gif:
        # From the exact frames, not the mp4: the art is a handful of flat
        # colours, so a 16-colour palette holds it losslessly.
        sinks.append(subprocess.Popen(
            _ffmpeg_in(W, H, fps) + [
                "-filter_complex",
                "split[a][b];[a]palettegen=max_colors=16:stats_mode=full[p];[b][p]paletteuse=dither=none",
                "-loop", "0", out_base + ".gif"],
            stdin=subprocess.PIPE))

    if jobs == 1:
        _init_worker(scene, rows, cols, scale)
        results = map(_render_bytes, frames)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                   initargs=(scene, rows, cols, scale))
        results = pool.map(_render_bytes, frames)

    sheet = []
    t0 = time.time()
    try:
        for i, (f, buf) in enumerate(zip(frames, results)):
            for sink in sinks:
                sink.stdin.write(buf)
            if f == 0 or (preview and f % max(1, n // 8) == 0):
                img = Image.frombytes("RGB", (W, H), buf)
                if f == 0:
                    img.save(out_base + ".webp", quality=92)
                if preview and f % max(1, n // 8) == 0:
                    sheet.append(img.resize((W // 3, H // 3), Image.NEAREST))
            print(f"\r  frame {i + 1}/{len(frames)}  ({jobs} workers)", end="", flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
        for sink in sinks:
            sink.stdin.close()
            sink.wait()
    print(f"  {time.time() - t0:.1f}s")

    if preview and sheet:
        cols_s = 4
        sw, sh = sheet[0].size
        s = Image.new("RGB", (sw * cols_s, sh * math.ceil(len(sheet) / cols_s)))
        for i, im in enumerate(sheet):
            s.paste(im, ((i % cols_s) * sw, (i // cols_s) * sh))
        s.save(preview)
    return mp4


# ── decoration passes (shared by scenes) ─────────────────────────────────────

def outlines(cells, glyph, color, frame, n_frames, colors, weights,
             p_line=0.6, p_ghost=0.18, p_inner=0.55, depth_jump=0.06):
    """Contour strokes: just outside the silhouette, a sparser 'ghost' ring a
    cell further out (vertical and diagonal runs only), and lines along depth
    edges inside the body where one surface passes in front of another."""
    filled = glyph >= 0
    shape = glyph.shape
    b = blur3(cells.cov)
    gy, gx = np.gradient(b)
    stroke = stroke_for(-gy, gx)
    pick = boil(frame, n_frames, shape, 31)
    r, c = np.indices(shape)
    cdx = np.searchsorted(np.cumsum(weights) / np.sum(weights), hash01(r, c, 77, (frame // 6) % (n_frames // 6)))
    pal = np.asarray(colors)[np.minimum(cdx, len(colors) - 1)]
    vert = stroke == gid("│")
    dotted = np.where(vert & (hash01(r, c, 5) < 0.4), gid("╎"), stroke)

    ring1 = dilate(filled) & ~filled
    sel = ring1 & (pick < p_line) & (np.hypot(gx, gy) > 0.02)
    glyph = np.where(sel, dotted, glyph)
    color = np.where(sel[..., None], pal, color)

    ring2 = dilate(dilate(filled)) & ~dilate(filled)
    # A ghost ring cell borrows the stroke of the silhouette next to it.
    sel2 = ring2 & (pick > 1 - p_ghost) & (stroke != gid("─"))
    glyph = np.where(sel2, dotted, glyph)
    color = np.where(sel2[..., None], pal, color)

    d = np.where(np.isfinite(cells.depth), cells.depth, 1e3)
    # Only real occlusion edges: the neighbour is a different surface *and*
    # sits clearly behind. Depth alone fires all over surfaces seen at a
    # grazing angle.
    jump = np.zeros(shape, bool)
    for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
        nb = np.roll(d, s, axis=ax)
        nbp = np.roll(cells.part, s, axis=ax)
        jump |= (nb - d > depth_jump) & (nb < 1e3) & (nbp != cells.part)
    dyy, dxx = np.gradient(np.clip(d, d.min(), d.min() + 2 * depth_jump))
    sel3 = jump & filled & (pick < p_inner)
    glyph = np.where(sel3, stroke_for(-dyy, dxx), glyph)
    color = np.where(sel3[..., None], pal, color)
    return glyph, color


MARK_GLYPHS = ["▘", "▝", "▖", "▗", ":", "│", "─", "╱", "■", "▪", "+"]


def markers(glyph, color, anchors, frame, n_frames, extra=(), white=PALETTE["white"]):
    """Small white clusters pinned to anchor cells — the HUD-like ticks at the
    extremities. Each re-rolls every few frames."""
    rows, cols = glyph.shape
    pool = MARK_GLYPHS + list(extra)
    for k, (r0, c0) in enumerate(anchors):
        epoch = (frame // 3) % (n_frames // 3)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1, 2):
                r, c = r0 + dr, c0 + dc
                if not (0 <= r < rows and 0 <= c < cols):
                    continue
                h = float(hash01(k, dr + 5, dc + 5, epoch))
                if h < 0.45:
                    continue
                g = pool[int(hash01(k, dr + 5, dc + 5, epoch, 3) * len(pool))]
                glyph[r, c] = gid(g)
                color[r, c] = white
    return glyph, color


def to_cell(cam, p, rows, cols):
    sx, sy, _ = cam.project(np.asarray(p, float)[None])
    aspect = (cols * CELL_W) / (rows * CELL_H)
    x = (sx[0] / aspect * 0.5 + 0.5) * cols
    y = (0.5 - sy[0] * 0.5) * rows
    return int(y), int(x)
