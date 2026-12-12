"""The glyph atlas: square 10x10 cells.

Letters, digits and punctuation are rasterised, without anti-aliasing, from a
bold slab-serif monospace (Courier New Bold if the system has it, else a free
Courier clone: Nimbus Mono PS / FreeMono / Liberation Mono), at 13 px, so
they read as chunky pixel serifs. Set GLYPHANIM_FONT to use another .ttf/.otf.
With no usable font, the hand-drawn 5x7 set below is used instead.

Blocks, dots, diamonds, reticle corners and the line pieces are drawn here,
on the pixel grid. Line pieces span the whole cell edge to edge so that
neighbouring cells join into one continuous stroke.

Covers Latin A-Z, digits, the full Mongolian Cyrillic alphabet (Ө, Ү
included) and the symbols the style leans on. Lowercase input is upper-cased.
"""

import os

import numpy as np

# Glyph presets: "big" is the bold serif in 10x10 cells (words you read);
# "small" the hand-drawn 5x7 in 6x8 cells (fine grids, where the figure's
# shape is the picture). Pick with GLYPHANIM_GLYPHS or font.use().
PRESETS = {
    "big": dict(cell=(10, 10), ttf=True),
    "small": dict(cell=(6, 8), ttf=False),
}
CELL_W, CELL_H = 10, 10
FONT_PX = 13
FONT_CANDIDATES = [
    os.environ.get("GLYPHANIM_FONT", ""),
    "/usr/share/fonts/msttcore/courbd.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Courier_New_Bold.ttf",
    "/Library/Fonts/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "/usr/share/fonts/urw-base35/NimbusMonoPS-Bold.otf",
    "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
    "/usr/share/fonts/texlive-gnu-freefont/FreeMonoBold.otf",
    "/usr/share/fonts/gnu-free/FreeMonoBold.otf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
]

_G = {
    # ── Latin ────────────────────────────────────────────────────────────
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "J": ["..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "Q": [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "#.#.#", ".#.#."],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Z": ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
    # ── digits ───────────────────────────────────────────────────────────
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    # ── Cyrillic (letters shaped like Latin ones are aliased below) ─────
    "Б": ["#####", "#....", "#....", "####.", "#...#", "#...#", "####."],
    "Г": ["#####", "#....", "#....", "#....", "#....", "#....", "#...."],
    "Д": ["..##.", ".#.#.", ".#.#.", ".#.#.", ".#.#.", "#####", "#...#"],
    "Ё": [".#.#.", "#####", "#....", "####.", "#....", "#....", "#####"],
    "Ж": ["#.#.#", "#.#.#", ".###.", "..#..", ".###.", "#.#.#", "#.#.#"],
    "З": [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    "И": ["#...#", "#...#", "#..##", "#.#.#", "##..#", "#...#", "#...#"],
    "Й": [".#.#.", "..#..", "#...#", "#..##", "#.#.#", "##..#", "#...#"],
    "Л": ["..###", ".#..#", ".#..#", ".#..#", ".#..#", ".#..#", "#...#"],
    "П": ["#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#...#"],
    "У": ["#...#", "#...#", "#...#", ".####", "....#", "#...#", ".###."],
    "Ү": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Ө": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", ".###."],
    "Ф": ["..#..", ".###.", "#.#.#", "#.#.#", ".###.", "..#..", "..#.."],
    "Ц": ["#..#.", "#..#.", "#..#.", "#..#.", "#..#.", "#####", "....#"],
    "Ч": ["#...#", "#...#", "#...#", ".####", "....#", "....#", "....#"],
    "Ш": ["#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####"],
    "Щ": ["#.#.#", "#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####", "....#"],
    "Ъ": ["##...", ".#...", ".#...", ".###.", ".#..#", ".#..#", ".###."],
    "Ы": ["#...#", "#...#", "#...#", "###.#", "#..##", "#..##", "###.#"],
    "Ь": ["#....", "#....", "#....", "####.", "#...#", "#...#", "####."],
    "Э": [".###.", "#...#", "....#", ".####", "....#", "#...#", ".###."],
    "Ю": ["#..#.", "#.#.#", "#.#.#", "###.#", "#.#.#", "#.#.#", "#..#."],
    "Я": [".####", "#...#", "#...#", ".####", "..#.#", ".#..#", "#...#"],
    # ── symbols ──────────────────────────────────────────────────────────
    "#": [".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "×": [".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "....."],
    "·": [".....", ".....", ".....", ".##..", ".##..", ".....", "....."],
    ".": [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
    ":": [".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."],
    "♥": [".....", ".#.#.", "#####", "#####", ".###.", "..#..", "....."],
    "¶": [".####", "###.#", "###.#", ".##.#", "..#.#", "..#.#", "..#.#"],
    "*": [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "-": [".....", ".....", ".....", ".###.", ".....", ".....", "....."],
    "$": ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
    "%": ["##..#", "##.#.", "..#..", "..#..", ".#...", "#.##.", "..##."],
    "@": [".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."],
    "!": ["..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."],
    "?": [".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."],
    "<": ["...#.", "..#..", ".#...", "#....", ".#...", "..#..", "...#."],
    ">": [".#...", "..#..", "...#.", "....#", "...#.", "..#..", ".#..."],
    "/": ["....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."],
    "\\": ["#....", "#....", ".#...", "..#..", "...#.", "....#", "....#"],
    "_": [".....", ".....", ".....", ".....", ".....", ".....", "#####"],
    "■": [".....", "#####", "#####", "#####", "#####", "#####", "#####"],
    "▪": [".....", ".....", ".###.", ".###.", ".###.", ".....", "....."],
    "▘": ["###..", "###..", "###..", ".....", ".....", ".....", "....."],
    "▝": ["..###", "..###", "..###", ".....", ".....", ".....", "....."],
    "▖": [".....", ".....", ".....", ".....", "###..", "###..", "###.."],
    "▗": [".....", ".....", ".....", ".....", "..###", "..###", "..###"],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
    # tracking-reticle corners
    "⌜": ["###..", "#....", "#....", ".....", ".....", ".....", "....."],
    "⌝": ["..###", "....#", "....#", ".....", ".....", ".....", "....."],
    "⌞": [".....", ".....", ".....", ".....", "#....", "#....", "###.."],
    "⌟": [".....", ".....", ".....", ".....", "....#", "....#", "..###"],
}

# Cyrillic letters that are drawn exactly like a Latin one.
for cyr, lat in zip("АВЕКМНОРСТХ", "ABEKMHOPCTX"):
    _G[cyr] = _G[lat]


def _hand(rows):
    """A hand-drawn 5x7 glyph, placed in the cell."""
    a = np.zeros((CELL_H, CELL_W), bool)
    oy, ox = (CELL_H - 7) // 2, (CELL_W - 5) // 2 if CELL_W > 6 else 0
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            a[y + oy, x + ox] = ch == "#"
    return a


def _load_font():
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for path in FONT_CANDIDATES:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, FONT_PX)
            except OSError:
                pass
    return None


def _ttf_glyph(font, ch, cap_top):
    """`ch` rasterised with no anti-aliasing, centred across the cell, its cap
    line on the cell's second row; None if the font has no ink for it."""
    from PIL import Image, ImageDraw
    im = Image.new("L", (4 * CELL_W, 4 * CELL_H), 0)
    d = ImageDraw.Draw(im)
    d.fontmode = "1"
    d.text((CELL_W, CELL_H), ch, fill=255, font=font)
    ink = np.asarray(im) > 127
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    out = np.zeros((CELL_H, CELL_W), bool)
    dx = (CELL_W - (xs.max() - xs.min() + 1)) // 2 - xs.min()
    dy = 1 - (CELL_H + cap_top)
    y, x = ys + dy, xs + dx
    ok = (y >= 0) & (y < CELL_H) & (x >= 0) & (x < CELL_W)
    out[y[ok], x[ok]] = True
    return out


def _drawn():
    """Glyphs drawn on the pixel grid rather than taken from the font."""
    w, h = CELL_W, CELL_H
    p = {}

    def z():
        return np.zeros((h, w), bool)

    small = w < 8
    a = z(); a[1:h - 1, 0 if small else 1:w - 1] = True; p["■"] = a
    a = z(); a[h // 2 - 2:h // 2 + 1, w // 2 - 2:w // 2 + 1] = True; p["▪"] = a
    a = z()
    for y in range(h):
        r = (h - 2) // 2 - abs(y - (h - 1) / 2) + 0.5
        if r > 0:
            a[y, int(round(w / 2 - r)):int(round(w / 2 + r))] = True
    p["◆"] = a
    if small:
        a = z(); a[h // 2 - 1, w // 2 - 1] = True; p["·"] = a
        a = z(); a[h // 2 - 1, 0:w - 1] = True; a[1:h - 2, w // 2 - 1] = True; p["+"] = a
    else:
        a = z(); a[h // 2 - 1:h // 2 + 1, w // 2 - 1:w // 2 + 1] = True; p["·"] = a
        a = z(); a[h // 2 - 1:h // 2 + 1, 2:w - 2] = True; a[2:h - 2, w // 2 - 1:w // 2 + 1] = True; p["+"] = a
    a = z(); a[1:h // 2 - 1, 1:w // 2 - 1] = True; p["▘"] = a
    p["▝"] = p["▘"][:, ::-1].copy()
    p["▖"] = p["▘"][::-1].copy()
    p["▗"] = p["▘"][::-1, ::-1].copy()
    a = z(); a[1, 1:w // 2 + 1] = True; a[1:h // 2 + 1, 1] = True; p["⌜"] = a
    p["⌝"] = p["⌜"][:, ::-1].copy()
    p["⌞"] = p["⌜"][::-1].copy()
    p["⌟"] = p["⌜"][::-1, ::-1].copy()
    p[" "] = z()
    # line pieces, edge to edge
    a = z(); a[:, w // 2 - 1] = True; p["│"] = a
    a = z(); a[h // 2 - 1, :] = True; p["─"] = a
    a = z(); a[0::3, w // 2 - 1] = True; a[1::3, w // 2 - 1] = True; p["╎"] = a
    a = z(); a[h // 2 - 1, 0::3] = True; a[h // 2 - 1, 1::3] = True; p["╌"] = a
    a = z()
    for y in range(h):
        a[y, min(w - 1, int((h - 1 - y) * w / h))] = True
    p["╱"] = a
    p["╲"] = a[::-1].copy()
    return p


def _build(ttf=True):
    drawn = _drawn()
    font = _load_font() if ttf else None
    cap_top = font.getbbox("H")[1] if font else 0
    glyphs = {}
    for ch, rows in _G.items():
        if ch in drawn:
            continue
        g = _ttf_glyph(font, ch, cap_top) if font else None
        glyphs[ch] = g if g is not None else _hand(rows)
    glyphs.update(drawn)
    return glyphs, (font.path if font else "hand-drawn 5x7")


def use(preset):
    """Switch the glyph set: rebuilds the atlas and the cell size."""
    global CELL_W, CELL_H, GLYPHS, FONT_SOURCE, CHARS, INDEX, ATLAS, PRESET
    cfg = PRESETS[preset]
    CELL_W, CELL_H = cfg["cell"]
    GLYPHS, FONT_SOURCE = _build(cfg["ttf"])
    # Index everything into one atlas so a whole grid renders with one gather.
    CHARS = list(GLYPHS)
    INDEX = {c: i for i, c in enumerate(CHARS)}
    ATLAS = np.stack([GLYPHS[c] for c in CHARS])  # (n, CELL_H, CELL_W)
    PRESET = preset


use(os.environ.get("GLYPHANIM_GLYPHS", "big"))


def gid(ch):
    ch = ch.upper() if ch not in GLYPHS else ch
    if ch not in INDEX:
        raise KeyError(f"glyph {ch!r} is not in the font")
    return INDEX[ch]


def bitmap(ch):
    """The whole cell for `ch` (for free-floating glyphs)."""
    return GLYPHS[CHARS[gid(ch)]]
