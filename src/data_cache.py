"""
data_cache.py - preprocess all images once and save them to data/processed_v4.npz,
so the training scripts start quickly the next time.
"""
import numpy as np

from config import DATA_DIR

CACHE = DATA_DIR / "processed_v4.npz"
KEYS = ("x", "y", "fold", "names")


def get_data():
    if not CACHE.exists():
        from data import load_dataset
        print("Preprocessing all images (only the first time) ...")
        d = load_dataset()
        np.savez_compressed(CACHE, **{f"{s}__{k}": v[k] for s, v in d.items() for k in KEYS})
    z = np.load(CACHE)
    sets = sorted({k.split("__")[0] for k in z.files})
    return {s: {k: z[f"{s}__{k}"] for k in KEYS} for s in sets}
