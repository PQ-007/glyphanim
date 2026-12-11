# glyphanim

Animated glyph-art loops: a 3D scene drawn in a hand-made 5×7 pixel font, in
four flat colours, with contour strokes, white marker clusters and tumbling
glyph particles. Output is a seamless 1080×1080 mp4 loop plus a webp poster,
ready for `cover:` / `coverVideo:`.

Needs Python 3 with `numpy` and `Pillow` (`pip install -r requirements.txt`), plus `ffmpeg`.

```sh
python3 dancer.py motions/05_20.bvh                 # -> out/dancer.mp4 + .webp
python3 dancer.py motions/05_20.bvh --name x --gif  # also write a GIF
python3 head.py                                     # the procedural bust
```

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
| `font.py` | the bitmap font (Latin, digits, all Mongolian Cyrillic, symbols) and the edge-to-edge line pieces that contours are drawn with |
| `engine.py` | ray-marches the scene at the grid's resolution (3×3 rays per cell), reduces that to per-cell coverage, depth, light and material, then composes glyphs, contour strokes, markers and particles, and encodes |
| `mocap.py` | BVH reader, forward kinematics, loop search and seam blend |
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

MIT, see [LICENSE](LICENSE). The motion clips in `motions/` come from the CMU
Motion Capture Database, which may be used freely (see `motions/README.md`).
