"""Prepare only the held-out splits used to evaluate a completed run."""

import hashlib

import numpy as np

from config import KAGGLE_URL, RAW_DIR, SEED
from data import N_COMP_TEST, N_NEG_TEST, NOT_A_DIGIT, base_index, load_hoda
from data import load_kaggle, load_uhat_digits, load_uhat_letters
from download_data import HODA, KAGGLE, download, unzip
from negatives import make_composites, make_negatives


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_test_sources(*, manifest):
    """Get the evaluation archives and verify shared sources before extraction."""
    if manifest.get("seed") != SEED:
        raise ValueError("The saved training seed does not match the dataset split seed.")

    kaggle_dir = RAW_DIR / "kaggle_urdu"
    uhat_dir = RAW_DIR / "uhat"
    shared_sources = (
        (KAGGLE_URL, kaggle_dir / "urdu-digits-dataset.zip", "urdu_digits_dataset_v3"),
        (KAGGLE + "hazrat/uhat-urdu-handwritten-text-dataset", uhat_dir / "uhat.zip",
         "data/data/digits_test_set"),
    )
    hashes = {}
    for url, path, check in shared_sources:
        expected = manifest.get("datasets", {}).get(path.name)
        if not expected:
            raise ValueError(f"Training manifest has no SHA-256 for {path.name}.")
        archive = download(url, path)
        actual = file_sha256(archive)
        if actual != expected:
            raise ValueError(
                f"{path.name} differs from the archive used for training. "
                "Restore the verified training archive before evaluating."
            )
        hashes[path.name] = actual
        unzip(archive, path.parent, check)

    name = "Test 20000.cdb"
    hoda_test = download(HODA + name.replace(" ", "%20"), RAW_DIR / "hoda" / name)
    hashes[name] = file_sha256(hoda_test)
    return hashes


def get_test_data(*, manifest):
    """Return the held-out splits and their source archive SHA-256 digests."""
    hashes = prepare_test_sources(manifest=manifest)
    print("Preparing held-out Kaggle and UHaT digits ...", flush=True)
    kaggle_images, kaggle_labels, kaggle_folds, kaggle_names = load_kaggle()
    in_test = kaggle_folds == -1
    test_groups = {base_index(name) for name in kaggle_names[in_test]}
    dev_groups = {base_index(name) for name in kaggle_names[~in_test]}
    if len(test_groups) != 100 or in_test.sum() != 1100 or test_groups & dev_groups:
        raise ValueError("Expected 100 disjoint Kaggle test originals and 1,100 test images.")
    kaggle_test = {
        "x": kaggle_images[in_test], "y": kaggle_labels[in_test], "names": kaggle_names[in_test],
    }
    uhat_images, uhat_labels = load_uhat_digits("test")

    print("Preparing held-out non-digit examples ...", flush=True)
    letters = load_uhat_letters("test")
    generated = make_negatives(N_NEG_TEST, seed=1001)
    composites, _ = make_composites(
        np.concatenate([kaggle_test["x"], uhat_images]),
        np.concatenate([kaggle_test["y"], uhat_labels]),
        N_COMP_TEST,
        seed=1004,
    )
    negative_images = np.concatenate([generated, letters, composites])
    negative_names = np.repeat(
        ["generated", "letter", "digit+strokes"], [len(generated), len(letters), len(composites)]
    )

    print("Preparing held-out HODA digits 1–9 ...", flush=True)
    hoda_images, hoda_labels = load_hoda("Test 20000.cdb")
    data = {
        "test": kaggle_test,
        "test_uhat": {"x": uhat_images, "y": uhat_labels},
        "test_neg": {
            "x": negative_images,
            "y": np.full(len(negative_images), NOT_A_DIGIT, dtype=np.int64),
            "names": negative_names,
        },
        "hoda_test": {"x": hoda_images, "y": hoda_labels},
    }
    return data, hashes
