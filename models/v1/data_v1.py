"""
data.py - loading, preprocessing and splitting the Urdu digits dataset.

IMPORTANT - why we do not use a random split:
The dataset has only 500 real handwritten images ("base"), 50 per digit.
Each was turned into 10 augmented copies (rotated, stretched, noisy...), giving
5,500 images. If we split the 5,500 images at random, copies of the SAME
handwritten digit end up in both train and test, and the test accuracy is
too optimistic (the CNN has already seen that exact digit, slightly rotated).

So we split by BASE image: a base image and all its copies always go to the
same part. Splits (per digit, out of 50 base images):
    dev  : 40 base images (+ their copies)  -> CNN training AND gate training
           (divided into 4 folds of 10 for cross-fitting, see train_cnn.py)
    test : 10 base images (+ their copies)  -> final evaluation only
"""
import csv

import numpy as np
from PIL import Image

from config import DATASET_DIR, IMG_SIZE, SEED

DIGIT_BOX = 40      # after preprocessing the digit fits in a 40x40 box ...
                    # ... centred in the 64x64 image


def preprocess(img):
    """Turn ANY digit image (dataset file, drawing, photo) into the standard
    format the CNN expects: 64x64 float array, white digit on black, the digit
    cropped, scaled to fit a 40x40 box (aspect ratio kept) and centred.

    The SAME function is used for training and in the demo app, so a digit
    drawn in the app looks like the training images."""
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    if g.mean() > 0.5:                 # black-on-white (paper / canvas) -> invert
        g = 1.0 - g
    ys, xs = np.where(g > 0.3)         # pixels that are ink
    if len(xs) == 0:                   # empty image
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # crop to the digit

    h, w = g.shape
    scale = DIGIT_BOX / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = Image.fromarray((g * 255).astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    canvas.paste(digit, ((IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def _load(path):
    return preprocess(Image.open(path))


def base_index(filename):
    """Which base image an image in images/ came from.

    The dataset does not say this directly, but the files are numbered in
    blocks of 11: img_00001..img_00011 come from base image 1,
    img_00012..img_00022 from base image 2, and so on (the first file of each
    block is an exact copy of the base image, the other 10 are augmented).
    We checked this: the first file of every block is pixel-identical to its
    base image, and the labels always match.  Returns a 0-based index."""
    number = int(filename.split("img_")[1][:5])
    return (number - 1) // 11


def is_original(filename):
    """True for the un-augmented copy of a base image (first file of a block)."""
    return (int(filename.split("img_")[1][:5]) - 1) % 11 == 0


def load_dataset():
    """Returns a dict with the preprocessed images and labels of each split."""
    # --- all 5,500 images (base + augmented), labels from labels.csv
    with open(DATASET_DIR / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["filename"])
    images = np.stack([_load(DATASET_DIR / "images" / r["filename"]) for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    names = [r["filename"] for r in rows]

    # --- which base image (0..499) each image belongs to
    group = np.array([base_index(n) for n in names])
    base_labels = np.zeros(500, dtype=np.int64)
    base_labels[group] = labels

    # --- split the BASE images per digit: 40 dev (in 4 folds of 10) / 10 test
    rng = np.random.default_rng(SEED)
    fold_of_base = np.empty(500, dtype=np.int64)    # 0..3 = dev fold, -1 = test
    for d in range(10):
        idx = rng.permutation(np.where(base_labels == d)[0])
        fold_of_base[idx[:40]] = np.arange(40) % 4
        fold_of_base[idx[40:]] = -1
    fold = fold_of_base[group]            # every image follows its base image

    data = {}
    for s, m in (("dev", fold >= 0), ("test", fold < 0)):
        data[s] = {"x": images[m], "y": labels[m], "fold": fold[m],
                   "names": [n for n, k in zip(names, m) if k]}
    return data
