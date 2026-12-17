"""
preprocess.py - turns ANY digit image into one standard form for the CNN.

Why this matters: the training images (scanned paper, two datasets) and the
digits drawn in the demo (thick mouse brush, thin pencil, grey or black) look
very different. A CNN only works well on images that look like its training
data, so ALL images - training and demo - go through the same steps:

  1. grayscale, and make the ink white on a black background
  2. small images (e.g. 28x28 scans) are first enlarged in GREY, so thin gaps
     between strokes survive; then binarise: ink = pixels brighter than
     50% (small scans) or 35% (big drawings, so faint pencil counts too)
     of the brightest pixel
  3. remove tiny specks (noise) far smaller than the digit itself
  4. crop to the digit and scale it to fit a 40 x 40 box (aspect ratio kept)
  5. STROKE NORMALISATION to a fixed pen width (5 px), so that a thin pencil
     line, a thick brush and a scanned pen stroke all look the same:
       a) thick strokes are ERODED (shrunk evenly from both sides) down to
          the pen width - this keeps the outline, e.g. the small teeth of ۳;
       b) the SKELETON (1-pixel centre line, with tiny side branches cut off)
          is redrawn with the pen width - this makes thin strokes thicker and
          keeps strokes connected where erosion would break them;
       the result is the union of a) and b).
  6. a blob (e.g. the dot of ۰) has no meaningful skeleton, so blobs are
     drawn as a small round dot instead
  7. centre in a 64 x 64 image, slight blur to smooth the edges
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import disk, skeletonize

SIZE = 64        # output image size
BOX = 40         # the digit is scaled to fit in a BOX x BOX square
PEN = 2          # pen radius after normalisation (stroke width = 2*PEN+1 = 5 px)
DOT = 5          # radius of the dot drawn for blob-like shapes (the digit ۰)
SPUR = 2         # side branches shorter than this (in pixels) are removed

EIGHT = np.ones((3, 3), dtype=int)


def endpoints(sk):
    """Skeleton pixels with exactly one neighbour (the ends of lines)."""
    neighbours = ndi.convolve(sk.astype(int), EIGHT, mode="constant") - sk
    return sk & (neighbours == 1)


def prune(sk, n=SPUR):
    """Morphological pruning (Gonzalez & Woods, Digital Image Processing):
    1. remove end pixels n times -> spurs shorter than n disappear,
       but real strokes also get n pixels shorter;
    2. grow the remaining line ends back by up to n pixels, only along the
       original skeleton -> real strokes get their full length again,
       removed spurs do not come back (they had no end left to grow from)."""
    thin = sk.copy()
    for _ in range(n):
        thin &= ~endpoints(thin)
    grow = endpoints(thin)
    for _ in range(n):
        grow = ndi.binary_dilation(grow, structure=EIGHT) & sk
    return thin | grow


def to_ink(img):
    """Steps 1-3: PIL image -> boolean array, True where there is ink."""
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    if np.median(border) > 0.5:          # light paper, dark ink -> invert
        g = 1.0 - g
    if g.max() < 0.1:                    # nothing drawn
        return np.zeros_like(g, dtype=bool)
    if max(g.shape) < 128:               # small scan: enlarge the GREY image first
        f = int(np.ceil(256 / max(g.shape)))
        g = np.asarray(Image.fromarray((g * 255).astype(np.uint8))
                       .resize((g.shape[1] * f, g.shape[0] * f), Image.BICUBIC),
                       dtype=np.float32) / 255.0
        ink = g > 0.5 * g.max()
    else:                                # big drawing/photo: also catch faint pencil
        ink = g > 0.35 * g.max()
    labels, n = ndi.label(ink)           # connected pieces of ink
    if n > 1:
        sizes = ndi.sum(ink, labels, range(1, n + 1))
        keep = 1 + np.where(sizes >= 0.05 * sizes.max())[0]
        ink = np.isin(labels, keep)
    return ink


def is_blob(ink):
    """A blob (like the dot ۰) is about as thick as it is long, and roughly
    round. Thickness ~ ink area / skeleton length.
    The roundness check (length at most 2x the width) stops a short, thick
    stroke - e.g. a quickly drawn ۱ - from being turned into a dot."""
    h, w = ink.shape
    if max(h, w) > 2.0 * min(h, w):
        return False
    length = max(1, skeletonize(ink).sum())
    thickness = ink.sum() / length
    return thickness > 0.35 * max(ink.shape)


def dot_image():
    """Step 6: every blob becomes this same picture, a round dot in the middle."""
    c = SIZE // 2
    yy, xx = np.ogrid[:SIZE, :SIZE]
    out = (yy - c) ** 2 + (xx - c) ** 2 <= DOT ** 2
    return ndi.gaussian_filter(out.astype(np.float32), 0.6).clip(0, 1)


def is_dot(images):
    """True for every preprocessed image (N, 64, 64) that is exactly the dot."""
    return np.all(np.abs(images - dot_image()) < 1e-6, axis=(1, 2))


def preprocess(img):
    """PIL image -> 64x64 float array in [0, 1], white normalised strokes on black."""
    out = np.zeros((SIZE, SIZE), dtype=bool)
    ink = to_ink(img)
    if not ink.any():
        return out.astype(np.float32)
    ys, xs = np.where(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # step 4: crop

    c = SIZE // 2
    if is_blob(ink):                                                   # step 6
        return dot_image()
    else:
        h, w = ink.shape
        scale = BOX / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        if scale < 1:   # shrinking: keep even thin lines (any partly-inked pixel counts)
            small = Image.fromarray(ink.astype(np.uint8) * 255).resize((nw, nh), Image.BILINEAR)
            big = np.asarray(small) > 0.2 * 255
        else:           # enlarging: nearest-neighbour keeps the gaps between strokes
            big = np.asarray(Image.fromarray(ink.astype(np.uint8) * 255)
                             .resize((nw, nh), Image.NEAREST)) > 127
            big = ndi.gaussian_filter(big.astype(np.float32), 0.3 * scale) > 0.5  # smooth steps
        skeleton = prune(skeletonize(big))                             # step 5b
        # step 5a: half stroke width = distance from the centre line to the edge
        half_width = np.median(ndi.distance_transform_edt(big)[skeleton]) if skeleton.any() else 0
        shrink = max(0, int(round(half_width - (PEN + 0.5))))
        eroded = ndi.binary_erosion(big, structure=disk(1), iterations=shrink) if shrink else big
        pen = ndi.binary_dilation(skeleton, structure=disk(PEN))
        y0, x0 = (SIZE - nh) // 2, (SIZE - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = pen[:nh, :nw] | eroded           # union of 5a and 5b
    return ndi.gaussian_filter(out.astype(np.float32), 0.6).clip(0, 1)  # step 7
