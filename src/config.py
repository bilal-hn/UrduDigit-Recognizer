"""
config.py - one place for all paths and settings.

All paths are relative to the project folder, so the same code runs on
Windows (your laptop) and on Google Colab without changes.
"""
import os
from pathlib import Path

import torch

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent.parent      # the project folder
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = RAW_DIR / "kaggle_urdu" / "urdu_digits_dataset_v3"
MODELS_DIR = Path(os.environ.get("URDU_DIGIT_RUN_DIR", ROOT / "runs" / "training"))
RESULTS_DIR = ROOT / "results"      # graphs + text results are saved here

for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- dataset
# Public Kaggle dataset (CC0 licence). This URL works without a Kaggle login.
KAGGLE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "muhammadhammadev/urdu-digits-dataset")
IMG_SIZE = 64                       # images are 64 x 64 grayscale
URDU_DIGITS = ["۰", "۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸", "۹"]

# ---------------------------------------------------------------- training
SEED = 42
# Uses the GPU automatically if there is one (e.g. on Colab), else the CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
