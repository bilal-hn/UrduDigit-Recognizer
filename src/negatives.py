"""
negatives.py - generates "NOT A DIGIT" example images (CNN class 10).

Problem it solves: a CNN with only 10 output classes MUST choose a digit, even
for a letter or a scribble - and it is often 100% "sure". So we add an 11th
class, "not a digit", and train it on drawings that are clearly not Urdu digits:
  * random scribbles (smooth curves through 5-9 random points)
  * Latin-letter-like shapes made of strokes: T Z E H X N M W K
  * symbols: hourglass, crossed box, plus, hash #, zigzag, star, spiral
  * near-horizontal straight lines (Urdu ۱ is (almost) vertical)

  * DIGIT + EXTRA STROKES (make_composite): a real digit with something
    added - a shape drawn around it (triangle, circle, box, arc), lines
    through it, a second digit next to / on top of it, or a scribble or
    letter-shape beside it. These look partly like a digit, so a CNN that
    only learned "letters and scribbles = not a digit" still read them as
    a digit with 99% confidence (e.g. an "a" drawn inside a big Λ -> ۵).

Shapes that look like real Urdu digits are deliberately NOT generated:
vertical lines (۱), V (۷), Λ (۸), circles/loops (۵), dots (۰), triangles.
Every shape gets random jitter, rotation, size and pen width, then goes
through the same preprocess() as every other image.
"""
import numpy as np
from PIL import Image, ImageDraw

from preprocess import preprocess

# Shapes as lists of polylines in a unit square (x, y), y pointing down.
SHAPES = {
    "T": [[(0, 0), (1, 0)], [(.5, 0), (.5, 1)]],
    "Z": [[(0, 0), (1, 0), (0, 1), (1, 1)]],
    "E": [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, .5), (.7, .5)]],
    "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, .5), (1, .5)]],
    "X": [[(0, 0), (1, 1)], [(1, 0), (0, 1)]],
    "N": [[(0, 1), (0, 0), (1, 1), (1, 0)]],
    "M": [[(0, 1), (0, 0), (.5, .6), (1, 0), (1, 1)]],
    "W": [[(0, 0), (.25, 1), (.5, .4), (.75, 1), (1, 0)]],
    "K": [[(0, 0), (0, 1)], [(1, 0), (0, .5), (1, 1)]],
    "hourglass": [[(0, 0), (1, 0), (0, 1), (1, 1), (0, 0)]],
    "crossed box": [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], [(0, 0), (1, 1)], [(1, 0), (0, 1)]],
    "plus": [[(.5, 0), (.5, 1)], [(0, .5), (1, .5)]],
    "hash": [[(.33, 0), (.33, 1)], [(.66, 0), (.66, 1)], [(0, .33), (1, .33)], [(0, .66), (1, .66)]],
    "zigzag": [[(0, .3), (.2, .7), (.4, .3), (.6, .7), (.8, .3), (1, .7)]],
    "star": [[(.5, 0), (.8, 1), (0, .35), (1, .35), (.2, 1), (.5, 0)]],
}


def _spiral(rng):
    t = np.linspace(0, rng.uniform(3, 5) * np.pi, 60)
    r = 0.1 + 0.4 * t / t.max()
    return [list(zip(0.5 + r * np.cos(t), 0.5 + r * np.sin(t)))]


def _scribble(rng):
    pts = rng.uniform(0, 1, size=(rng.integers(5, 10), 2))
    # smooth curve through the random points (simple Chaikin corner cutting)
    for _ in range(3):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        pts = np.empty((2 * len(q), 2))
        pts[0::2], pts[1::2] = q, r
    return [[tuple(p) for p in pts]]


def _flat_line(rng):
    angle = np.deg2rad(rng.uniform(-25, 25))          # within 25 degrees of horizontal
    dx, dy = 0.5 * np.cos(angle), 0.5 * np.sin(angle)
    return [[(0.5 - dx, 0.5 - dy), (0.5 + dx, 0.5 + dy)]]


def make_negative_image(rng):
    """Draws one random non-digit, black on white (like the app canvas)."""
    kind = rng.choice(list(SHAPES) + ["scribble"] * 6 + ["spiral", "line", "line"])
    if kind == "scribble":
        strokes = _scribble(rng)
    elif kind == "spiral":
        strokes = _spiral(rng)
    elif kind == "line":
        strokes = _flat_line(rng)
    else:
        strokes = SHAPES[kind]

    size = 200
    img = Image.new("L", (size, size), 255)            # black ink on white, like the app
    draw = ImageDraw.Draw(img)
    angle = np.deg2rad(rng.uniform(-15, 15))
    sx, sy = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)   # random aspect ratio
    for stroke in strokes:
        pts = []
        for x, y in stroke:
            x, y = (x - .5) * sx, (y - .5) * sy
            x, y = x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)
            x, y = x + rng.normal(0, .03), y + rng.normal(0, .03)   # hand-drawn wobble
            pts.append((size / 2 + x * size * 0.8, size / 2 + y * size * 0.8))
        draw.line(pts, fill=0, width=int(rng.integers(2, 14)), joint="curve")
    return img


def make_negative(rng):
    """One random non-digit, preprocessed (64x64)."""
    return preprocess(make_negative_image(rng))


def make_negatives(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([make_negative(rng) for _ in range(n)])


# ---------------------------------------------------------------- composites
COMPOSITE_KINDS = ["around", "around", "crossed", "two digits", "beside"]


def _paste(canvas, digit, cx, cy, scale):
    """Draws a preprocessed digit (64x64, white on black) onto the canvas,
    centred at (cx, cy), `scale` times bigger. Uses the brighter pixel, so
    strokes that overlap simply merge."""
    size = int(64 * scale)
    d = Image.fromarray((digit * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    box = (int(cx - size / 2), int(cy - size / 2))
    region = canvas.crop((box[0], box[1], box[0] + size, box[1] + size))
    canvas.paste(Image.fromarray(np.maximum(np.asarray(region), np.asarray(d))), box)


def _draw_shape(draw, strokes, cx, cy, w, h, width, rng):
    for stroke in strokes:
        pts = [(cx + (x - .5) * w + rng.normal(0, 3), cy + (y - .5) * h + rng.normal(0, 3))
               for x, y in stroke]
        draw.line(pts, fill=255, width=width, joint="curve")


def make_composite(digit, other, rng):
    """digit, other: two preprocessed Urdu digits (64x64). Returns one
    preprocessed "not a digit" image made of `digit` + extra strokes."""
    size = 300
    canvas = Image.new("L", (size, size), 0)            # white ink on black
    draw = ImageDraw.Draw(canvas)
    kind = rng.choice(COMPOSITE_KINDS)
    pen = int(rng.integers(6, 15))
    c = size / 2
    if kind == "around":                               # e.g. an "a" inside a big Λ
        _paste(canvas, digit, c + rng.normal(0, 8), c + rng.uniform(5, 25), 1.6)
        t = np.linspace(0, 2 * np.pi, 40)
        shapes = {
            "Λ": [[(0, 1), (.5, 0), (1, 1)]],
            "triangle": [[(0, 1), (.5, 0), (1, 1), (0, 1)]],
            "box": [[(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]],
            "circle": [list(zip(.5 + .5 * np.cos(t), .5 + .5 * np.sin(t)))],
            "arc": [list(zip(.5 + .5 * np.cos(t[:24]), .5 - .5 * np.sin(t[:24])))],
        }
        name = rng.choice(list(shapes))
        # sometimes big (the digit floats inside), sometimes small enough
        # that the shape touches or crosses the digit, as people often draw it
        size = rng.uniform(190, 260) if rng.random() < 0.5 else rng.uniform(130, 190)
        _draw_shape(draw, shapes[name], c, c, size, size * rng.uniform(0.85, 1.15), pen, rng)
    elif kind == "crossed":                            # lines through the digit
        _paste(canvas, digit, c, c, 2.0)
        for _ in range(int(rng.integers(1, 3))):
            # never near-vertical: a line along a ۱ would just look like ۱
            a = np.deg2rad(rng.choice([rng.uniform(-55, 55), rng.uniform(125, 235)]))
            dx, dy = 110 * np.cos(a), 110 * np.sin(a)
            draw.line([(c - dx, c - dy), (c + dx, c + dy)], fill=255, width=pen)
    elif kind == "two digits":                         # e.g. ۲۳ or two digits on top of each other
        gap = rng.uniform(20, 70)
        _paste(canvas, digit, c - gap, c + rng.normal(0, 10), 1.7)
        _paste(canvas, other, c + gap, c + rng.normal(0, 10), 1.7)
    else:                                              # "beside": digit + scribble / letter shape
        side = rng.choice([-1, 1])
        _paste(canvas, digit, c - side * 55, c, 1.6)
        strokes = _scribble(rng) if rng.random() < .5 else SHAPES[rng.choice(list(SHAPES))]
        _draw_shape(draw, strokes, c + side * 70, c + rng.normal(0, 15),
                    rng.uniform(70, 110), rng.uniform(70, 120), pen, rng)
    return preprocess(canvas)


def make_composites(digits, labels, n, seed, *, folds=None):
    """n composites from an array of preprocessed digits. Returns
    (images, index of the digit each composite was built from) - the index
    lets data.py keep a composite in the same fold as its digit. When folds
    are supplied, a second digit must come from the same fold as the first."""
    rng = np.random.default_rng(seed)
    # ۰ (a small dot) is never used: next to big strokes it is removed as a
    # speck, leaving a bare Λ or triangle - and a bare Λ is the digit ۸!
    not_zero = np.where(labels != 0)[0]
    src = rng.choice(not_zero, n)
    if folds is None:
        candidates = None
    else:
        digit_folds = folds[not_zero]
        candidates = {fold: not_zero[digit_folds == fold] for fold in np.unique(digit_folds)}
    images = []
    for i in src:
        pool = not_zero if candidates is None else candidates[folds[i]]
        images.append(make_composite(digits[i], digits[rng.choice(pool)], rng))
    return np.stack(images), src
