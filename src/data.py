"""
data.py - loads all image sources, preprocesses them and splits them.

SOURCES
  1. Kaggle "Urdu Digits Dataset" (the TARGET: Urdu digits)
     500 real handwritten base images (50 per digit), each with 10 augmented
     copies -> 5,500 images.
  2. UHaT (Ali et al., 2019): Urdu digits AND letters from 900+ writers,
     28x28 images. Digits: 6,606 train / 1,414 test -> more Urdu writers,
     and an independent Urdu test set. Letters: real handwritten
     "not a digit" examples (letters that look like digits are left out).
  3. HODA Persian digits (EXTRA pre-training data, see hoda.py)
     60,000 training + 20,000 test images from thousands of writers.
     Zeros are left out: Persian ۰ is often a small ring, which after
     scaling looks like ۵; the Urdu ۰ is a dot (the Kaggle data covers it).
  4. Generated "not a digit" drawings: scribbles, Latin letters, symbols,
     and "digit + extra strokes" made from real digits (see negatives.py).
     Together with the UHaT letters they form class 10. A "digit + strokes"
     image is always in the same split/fold as the digit it was made from.

CLEANING - training images that become the dot but are not ۰:
Preprocessing turns every blob into the same dot picture (the Urdu ۰).
A few Kaggle augmented copies are shrunk so much that a ۹, ۸ or ۴ becomes a
thick blob -> exactly the same picture as ۰. Such an image cannot be learned
(identical input, different label) and only teaches the CNN that a dot is
uncertain. They are removed from the DEV and PRE-TRAINING sets only; the
test sets are left untouched, so the reported test accuracy stays honest.

SPLITS - why we do not use a random split for the Kaggle data:
Augmented copies of the SAME handwritten digit must not end up in both train
and test (the test accuracy would be too optimistic). So we split by BASE
image: a base image and all its copies always go to the same part.
  dev  : 40 base images per digit (+ copies), in 4 folds of 10 for
         cross-fitting (see train_cnn.py) -> CNN fine-tuning + gate training
  test : 10 base images per digit (+ copies) -> final evaluation only
UHaT train digits and letters are randomly put into the same 4 dev folds;
UHaT test digits/letters are only used for evaluation.
HODA train is only used for pre-training; HODA test is an extra evaluation.
"""
import csv
import glob

import numpy as np
from PIL import Image

from config import DATASET_DIR, RAW_DIR, SEED
from hoda import read_cdb
from negatives import make_composites, make_negatives
from preprocess import is_dot, preprocess

NOT_A_DIGIT = 10                 # label of the extra class
N_NEG_DEV, N_NEG_TEST, N_NEG_PRETRAIN = 800, 1000, 4000
N_COMP_DEV, N_COMP_TEST = 2500, 1000    # 'digit + extra strokes' images
UHAT_DIR = RAW_DIR / "uhat" / "data" / "data"
# Urdu letters used as "not a digit". Left out because they look like digits:
# alif, alif mad aa, raa, rhraa, zaaa, zhaa (like ۱), bari yaa, daal, dhaal,
# zaal, laam (like ۷), waw (۹), haa2, haa3 (۵/۶), meem, hamza, ayn, ghain,
# noonghunna (۲/۴/۶).
LETTERS = ["baa", "paa", "taa", "ttaa", "seey", "jeem", "cheey", "haa1", "khaa",
           "seen", "sheen", "swaad", "zwaad", "twa", "zwaa", "faa", "qaaf", "kaaf",
           "gaaf", "noon", "choti yaa"]


def base_index(filename):
    """Which Kaggle base image an image in images/ came from.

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


def load_kaggle():
    with open(DATASET_DIR / "labels.csv", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])
    images = np.stack([preprocess(Image.open(DATASET_DIR / "images" / r["filename"]))
                       for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    names = np.array([r["filename"] for r in rows])

    group = np.array([base_index(n) for n in names])      # base image 0..499
    base_labels = np.zeros(500, dtype=np.int64)
    base_labels[group] = labels
    rng = np.random.default_rng(SEED)
    fold_of_base = np.empty(500, dtype=np.int64)          # 0..3 = dev fold, -1 = test
    for d in range(10):
        idx = rng.permutation(np.where(base_labels == d)[0])
        fold_of_base[idx[:40]] = np.arange(40) % 4
        fold_of_base[idx[40:]] = -1
    fold = fold_of_base[group]                             # copies follow their base
    return images, labels, fold, names


def load_uhat_digits(part):
    """part = 'train' or 'test'. Returns preprocessed images and labels."""
    files, labels = [], []
    for d in range(10):
        fs = sorted(glob.glob(str(UHAT_DIR / f"digits_{part}_set" / str(d) / "**" / "*.jpg"),
                          recursive=True))
        files += fs
        labels += [d] * len(fs)
    return np.stack([preprocess(Image.open(f)) for f in files]), np.array(labels)


def load_uhat_letters(part):
    files = []
    for name in LETTERS:
        files += sorted(glob.glob(str(UHAT_DIR / f"characters_{part}_set" / name / "**" / "*.jpg"),
                                  recursive=True))
    return np.stack([preprocess(Image.open(f)) for f in files])


def load_hoda(filename):
    raw, labels = read_cdb(RAW_DIR / "hoda" / filename)
    keep = labels != 0                                     # leave out Persian zeros
    images = np.stack([preprocess(Image.fromarray(im)) for im, k in zip(raw, keep) if k])
    return images, labels[keep]


def load_dataset(*, include_test=True):
    """Returns a dict of sets; each set has x (N,64,64), y (N,), fold (N,), names (N,)."""
    rng = np.random.default_rng(SEED)
    print("  Kaggle Urdu digits ...")
    kx, ky, kfold, knames = load_kaggle()
    print("  UHaT Urdu digits and letters ...")
    ux, uy = load_uhat_digits("train")
    lx = load_uhat_letters("train")
    print("  generated 'not a digit' drawings ...")
    neg_dev = make_negatives(N_NEG_DEV, seed=1000)
    neg_pre = make_negatives(N_NEG_PRETRAIN, seed=1002)
    print("  HODA Persian digits (takes a couple of minutes) ...")
    hx, hy = load_hoda("Train 60000.cdb")

    def make(x, y, fold=None, names=None):
        n = len(y)
        return {"x": x.astype(np.float32), "y": np.asarray(y, dtype=np.int64),
                "fold": np.full(n, -1) if fold is None else np.asarray(fold),
                "names": np.array([""] * n) if names is None else np.asarray(names)}

    not_digit = lambda n: np.full(n, NOT_A_DIGIT)
    random_folds = lambda n: rng.permutation(np.arange(n) % 4)
    # UHaT letters: half go to pre-training, half to the dev folds
    lperm = rng.permutation(len(lx))
    l_pre, l_dev = lx[lperm[:len(lx) // 2]], lx[lperm[len(lx) // 2:]][:2400]
    dev = kfold >= 0
    ufold = random_folds(len(uy))
    print("  'digit + extra strokes' drawings ...")
    dx, dy = np.concatenate([kx[dev], ux]), np.concatenate([ky[dev], uy])
    source_folds = np.concatenate([kfold[dev], ufold])
    comp_dev, src = make_composites(dx, dy, N_COMP_DEV, seed=1003, folds=source_folds)
    comp_fold = source_folds[src]
    parts = [  # (images, labels, folds, names) of everything in the dev set
        (kx[dev], ky[dev], kfold[dev], knames[dev]),
        (ux, uy, ufold, ["uhat"] * len(uy)),
        (comp_dev, not_digit(N_COMP_DEV), comp_fold, ["digit+strokes"] * N_COMP_DEV),
        (neg_dev, not_digit(N_NEG_DEV), random_folds(N_NEG_DEV), ["generated"] * N_NEG_DEV),
        (l_dev, not_digit(len(l_dev)), random_folds(len(l_dev)), ["letter"] * len(l_dev)),
    ]
    dev_set = make(*[np.concatenate([p[i] for p in parts]) for i in range(4)])
    pretrain = make(np.concatenate([hx, neg_pre, l_pre]),
                    np.concatenate([hy, not_digit(N_NEG_PRETRAIN + len(l_pre))]))
    for name, s in (("dev", dev_set), ("pre-training", pretrain)):     # CLEANING
        bad = is_dot(s["x"]) & (s["y"] != 0)
        print(f"  removed {bad.sum()} {name} images that become the dot but are not 0")
        for key in s:
            s[key] = s[key][~bad]
    data = {"dev": dev_set, "pretrain": pretrain}
    if not include_test:
        return data

    utx, uty = load_uhat_digits("test")
    ltx = load_uhat_letters("test")
    htx, hty = load_hoda("Test 20000.cdb")
    neg_test = make_negatives(N_NEG_TEST, seed=1001)
    comp_test, _ = make_composites(np.concatenate([kx[~dev], utx]),
                                   np.concatenate([ky[~dev], uty]), N_COMP_TEST, seed=1004)
    data.update({
        "test": make(kx[~dev], ky[~dev], names=knames[~dev]),          # Kaggle Urdu test
        "test_uhat": make(utx, uty),                                   # UHaT Urdu test
        "test_neg": make(np.concatenate([neg_test, ltx, comp_test]),    # not-a-digit test
                         not_digit(N_NEG_TEST + len(ltx) + N_COMP_TEST),
                         names=["generated"] * N_NEG_TEST + ["letter"] * len(ltx)
                         + ["digit+strokes"] * N_COMP_TEST),
        "hoda_test": make(htx, hty),
    })
    return data
