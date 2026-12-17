"""
download_data.py - downloads and unzips all datasets (about 60 MB in total).

  1. Kaggle "Urdu Digits Dataset" (M. Hammad, CC0)
     https://www.kaggle.com/datasets/muhammadhammadev/urdu-digits-dataset
  2. UHaT: Urdu handwritten digits + letters, 900+ writers (H. Ali et al.)
     https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset
     LICENCE: research/educational use only, must be cited, and the data
     may NOT be redistributed - so do not share the data/ folder.
  3. HODA Persian digits (Khosravi & Kabir, 2007), via
     https://github.com/amir-saniyan/HodaDatasetReader

All three download without a Kaggle login.
Run:  python src/download_data.py
"""
import argparse
import urllib.request
import zipfile

from config import RAW_DIR

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
HODA = "https://raw.githubusercontent.com/amir-saniyan/HodaDatasetReader/master/DigitDB/"


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading", path.name, "...")
        partial = path.with_suffix(path.suffix + ".partial")
        urllib.request.urlretrieve(url, partial)
        if path.suffix == ".zip" and not zipfile.is_zipfile(partial):
            raise ValueError(f"Expected a ZIP archive from {url}")
        partial.replace(path)
    return path


def unzip(path, target, check):
    if not (target / check).exists():
        print("Unzipping", path.name, "...")
        with zipfile.ZipFile(path) as z:
            # skip the big .npz copy in UHaT; zipfile refuses unsafe paths like "../"
            z.extractall(target, members=[m for m in z.namelist() if not m.endswith(".npz")])


def download_datasets(*, include_test=True):
    k = RAW_DIR / "kaggle_urdu"
    unzip(download(KAGGLE + "muhammadhammadev/urdu-digits-dataset", k / "urdu-digits-dataset.zip"),
          k, "urdu_digits_dataset_v3")
    u = RAW_DIR / "uhat"
    unzip(download(KAGGLE + "hazrat/uhat-urdu-handwritten-text-dataset", u / "uhat.zip"),
          u, "data/data/digits_train_set")
    hoda_files = ["Train 60000.cdb"]
    if include_test:
        hoda_files.append("Test 20000.cdb")
    for name in hoda_files:
        download(HODA + name.replace(" ", "%20"), RAW_DIR / "hoda" / name)
    print("All datasets ready in", RAW_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the handwriting datasets.")
    parser.add_argument("--training-only", action="store_true", help="Skip HODA's separate test archive.")
    download_datasets(include_test=not parser.parse_args().training_only)
