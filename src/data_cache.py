"""
data_cache.py - preprocess all images once and save them to data/processed_v4.npz,
so the training scripts start quickly the next time.
"""
import numpy as np

from config import DATA_DIR

CACHE = DATA_DIR / "processed_v5.npz"
TRAINING_CACHE = DATA_DIR / "processed_training_v2.npz"
KEYS = ("x", "y", "fold", "names")


def get_data(*, include_test=True):
    cache = CACHE if include_test else TRAINING_CACHE
    if not cache.exists():
        from data import load_dataset
        print("Preprocessing images (only the first time) ...")
        data = load_dataset(include_test=include_test)
        partial = cache.with_suffix(".partial.npz")
        np.savez_compressed(partial, **{f"{s}__{k}": v[k] for s, v in data.items() for k in KEYS})
        partial.replace(cache)
        return data
    with np.load(cache) as saved:
        sets = sorted({key.split("__")[0] for key in saved.files})
        return {s: {k: saved[f"{s}__{k}"] for k in KEYS} for s in sets}
