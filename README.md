# glyphanim

<p align="center">
  <img src="docs/sandbag.gif" width="540" alt="A boxer made of the word ЧИ works a hanging heavy bag, also made of ЧИ, drawn in small pixel glyphs in magenta, white, cyan and green">
</p>
<p align="center"><sub><code>python3 sandbag.py --gif</code>: recorded boxing footwork (CMU 14_03), a bag that swings when punches land</sub></p>

Animated glyph-art loops: a 3D scene drawn as a grid of pixel glyphs in four
flat colours, its bodies filled with words, with contour strokes, white
marker clusters, text ribbons laid in true perspective and tumbling glyph
particles. Output is a seamless 1080×1080 mp4 loop plus a webp poster (and
optionally a GIF), ready for `cover:` / `coverVideo:`.

Needs Python 3 with `numpy` and `Pillow` (`pip install -r requirements.txt`), plus `ffmpeg`.

```sh
python3 dancer.py motions/05_20.bvh                 # -> out/dancer.mp4 + .webp
python3 dancer.py motions/05_20.bvh --name x --gif  # also write a GIF
python3 head.py                                     # the procedural bust
python3 twin.py --gif                               # one of the idea pieces below
```

## Glyphs

Two glyph sets, picked per piece (`font.use()` or `GLYPHANIM_GLYPHS`):

- **big**: 10×10 cells, letters rasterised without anti-aliasing from a bold
  slab-serif monospace at 13 px (Courier New Bold if installed, else a free
  Courier clone: Nimbus Mono PS, FreeMono or Liberation Mono; or set
  `GLYPHANIM_FONT` to any .ttf/.otf). 54×54 cells at 2× = 1080 px. For words
  you read.
- **small**: the hand-drawn 5×7 set in 6×8 cells, for fine grids where the
  figure's shape is the picture.

Both cover Latin, digits, the full Mongolian Cyrillic alphabet (Ө, Ү) and the
symbols the style uses; blocks, diamonds, dots, reticle corners and line
pieces are drawn on the pixel grid. No font file is shipped.

## Idea pieces

Mocap figures with props, each built around one idea (`figure.py` has the
shared pieces: `Motion`, `Body`, `Material`, `FigureScene`, two-bone IK):

| script | idea |
| --- | --- |
| `twin.py` | a person (ХҮН) and their mirrored copy (ХУУЛБАР) a moment ahead of them; ТААМАГ ("guess") arcs over the glass into the person's head |
| `sisyphus.py` | a figure pushing a boulder up a slope that slides back under them; ДАХИН ("again") turns round the boulder |
| `reader.py` | a seated reader; НОМ ("book") flows from the book into the face and ИНТЕРНЕТ+ХИЙМЭЛ ОЮУН spirals out of the back of the head |
| `balance.py` | tai chi, filled with ТЭНЦЭЛ; each hand trails its half of арга билиг as a ribbon along the path it just took |
| `sandbag.py` | a boxer with real footwork works a heavy bag, both made of ЧИ; the bag hangs where the most punches land and swings as a pendulum pushed by the fists, simulated until the swing repeats so the loop is seamless |
| `wizard.py` | a figure casts a spell; sparks leave the hands and build a turning icosahedron of БҮТЭЭ ("build"); the caster is ШИДТЭН ("wizard") |
| `more.py` | a runner chases a bait (green) dangling from a rod strapped to their own back, filled with ИЛҮҮ ("more"); things stream past behind them |

Their clips are fetched on first run into `motions/cache/`.

Ribbons: a scene's `ribbons(frame)` returns `engine.Quad`s; `engine.ribbon()`
lays text along any 3D polyline (a Bézier, a circle, a hand's recent path
from `FigureScene.trail()`), scrolling loop-safely. Each glyph is mapped
through its quad's homography, so it foreshortens and reads mirrored from
behind, and is hidden where the body is in front.

## From a prompt

Describe a motion; `make.py` finds the closest of the ~2,500 described clips
in the CMU motion-capture library, downloads it (cached in `motions/cache/`,
not committed) and renders a figure in small glyphs, its body filled with
your word.

```bash
python3 make.py 'someone doing a cartwheel "ДУГУЙ"' --gif     # word in quotes
python3 make.py "drunk walk" --word СОГТУУ --size fine --gif
python3 make.py "boxing" --list                               # see the matches
python3 make.py "boxing" --pick 3 --gif                       # take the 4th
```

- `--size fine` (180×135 tiny cells: the shape is the picture), `medium`
  (90×67, default), `big` (54×54 bold serif, readable words).
- `--colors neon|magenta|cyan|green|white`; `--yaw DEG`, or say "side view",
  "from behind" or "front" in the prompt.
- Clips that travel (walks, runs, cartwheels) are kept in place,
  treadmill-style. Output goes to `out/<clip>-<word>.{mp4,gif,webp}`.

## Natural motion: motion capture

`dancer.py` drives a figure with real recorded human motion (BVH). Any clip
from the CMU Motion Capture Database works. The CMU data is free for any use,
and the BVH conversions are mirrored at
https://github.com/meshula/cmu-mocap. The file `cmu-mocap-index-text.txt`
there lists every motion, for example `05_*` (modern dance), `13_*`/`16_*`
(jumps) and `15_04` (Egyptian walk, the Twist).

```sh
curl -LO https://raw.githubusercontent.com/meshula/cmu-mocap/master/data/005/05_07.bvh
python3 dancer.py 05_07.bvh --name pirouette
```

In code, `mocap.motion_file("05_07")` does the same: it returns the clip
from `motions/` if it is there, else downloads it once into `motions/cache/`.

The loop is picked automatically. `mocap.best_loop` scores every 3–4.8 s
window on how well its last pose meets its first, and on how much the hands,
feet and head move, so it does not settle on someone standing still. The
seam is then blended over 10 frames.

Renders go to `out/` (not committed). To use one as a cover on the fartquart site,
copy the pair into that repo's `public/cover_mp4/mp4/` and `public/cover_mp4/webp/`,
then in the note:

```yaml
cover: cover_mp4/webp/<name>.webp
coverVideo: cover_mp4/mp4/<name>.mp4
```

## How it works

| file | role |
| --- | --- |
| `font.py` | the two glyph sets (see Glyphs) and the edge-to-edge line pieces that contours are drawn with |
| `engine.py` | ray-marches the scene at the grid's resolution (a few rays per cell), reduces that to per-cell coverage, depth, light and material, then composes glyphs, contour strokes, markers, text ribbons and particles, and encodes in parallel |
| `mocap.py` | BVH reader, forward kinematics, loop search, seam blend, and the CMU clip downloader |
| `figure.py` | mocap figures as distance fields, word-filled materials, and the base scene the idea pieces and `make.py` build on |
| `make.py` | prompt → clip search → figure render |
| `cover.py` | renders the idea pieces as 16:9 cards (mp4 + webp poster + GIF preview): auto-frames each subject, drops ribbons, and fills shapes denser (`DENSITY`, `BACKING`, optional `GLOW`) |
| `dancer.py` | mocap-driven figure: tapered limbs on the skeleton, coloured by part; hands and feet shed glyphs when they move fast |
| `head.py` | a procedural scene: the distance field, how light maps to glyphs and colours, where markers sit, and how particles are born and move |

A new piece is a new scene file that follows `head.py`. It needs:

- `camera(frame)`
- `sdf(points)`
- `surface(points, normals, rays)`, which returns `part`, `shade` and any extra per-cell data
- `style(cells, frame)`, which turns cells into glyph ids and colours
- `decorate(...)`
- `particles(frame)`

Rules that keep the loop seamless:

- Everything is a function of `frame % n_frames`.
- Use `engine.boil` for flicker and `engine.particle_clock` for particle lives. Both only use periods that divide the loop length.
- Motion uses `sin`/`cos` of `2π·frame/n_frames`.

Changing the word: edit `WORD` / `STREAM` in the scene. Any character in
`font.py` works, and lowercase is upper-cased.

## License

MIT, see [LICENSE](LICENSE). The motion clips in `motions/` (and those
downloaded into `motions/cache/`) come from the CMU Motion Capture Database,
which may be used freely (see `motions/README.md`).
