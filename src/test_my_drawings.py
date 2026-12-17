"""
test_my_drawings.py - test the whole system on YOUR OWN images
(e.g. digits collected from classmates = a real-world test set).

Put the images in folders named after the correct answer:
    my_test_set/0/...png     my_test_set/1/...jpg   ...   my_test_set/9/...
    my_test_set/not_a_digit/...   (letters, scribbles - optional)
Photos of paper or screenshots of drawings both work (any size, any colour).

Run:  python src/test_my_drawings.py            (uses the folder my_test_set)
      python src/test_my_drawings.py some\\other\\folder
Prints the result for every image and saves results/my_test_set.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from anfis import ANFIS
from cnn import DigitCNN
from config import DEVICE, MODELS_DIR, RESULTS_DIR, ROOT
from data import NOT_A_DIGIT
from features import FEATURE_NAMES, FeatureScaler, certainty_features
from preprocess import preprocess


def load_system():
    cnn = DigitCNN().to(DEVICE)
    cnn.load_state_dict(torch.load(MODELS_DIR / "cnn.pt", map_location=DEVICE))
    cnn.eval()
    cfg = json.loads((MODELS_DIR / "gate_config.json").read_text())
    anfis = ANFIS(4, cfg["n_mfs"], FEATURE_NAMES)
    anfis.load_state_dict(torch.load(MODELS_DIR / "anfis.pt", map_location="cpu"))
    return cnn, anfis, FeatureScaler.from_state(cfg["scaler"]), cfg["threshold"]


def decide(img, cnn, anfis, scaler, threshold):
    """Returns (preprocessed image, CNN class, decision text)."""
    x = preprocess(img)
    with torch.no_grad():
        probs = torch.softmax(cnn(torch.from_numpy(x)[None, None].to(DEVICE)), 1).cpu().numpy()
    pred = int(probs.argmax())
    p_wrong = anfis.predict_wrong_prob(
        torch.from_numpy(scaler.transform(certainty_features(probs, x[None])))).item()
    if pred == NOT_A_DIGIT:
        return x, pred, "not a digit"
    if p_wrong >= threshold:
        return x, pred, "ask a human"
    return x, pred, f"accept {pred}"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "my_test_set"
    files = sorted(p for p in folder.glob("*/*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not files:
        print(f"No images found. Put them in {folder}\\<digit>\\ or {folder}\\not_a_digit\\")
        return
    system = load_system()
    counts = {"correct": 0, "wrong": 0, "asked": 0}
    tiles = []
    for f in files:
        truth = NOT_A_DIGIT if f.parent.name == "not_a_digit" else int(f.parent.name)
        x, pred, decision = decide(Image.open(f), *system)
        if decision == "ask a human":
            outcome = "asked"
        elif pred == truth:
            outcome = "correct"
        else:
            outcome = "wrong"
        counts[outcome] += 1
        print(f"{f.parent.name}/{f.name:30s} -> {decision:12s} [{outcome}]")
        tile = Image.new("L", (96, 116), 40)
        tile.paste(Image.fromarray((x * 255).astype(np.uint8)).resize((96, 96)), (0, 0))
        ImageDraw.Draw(tile).text((3, 100), f"{f.parent.name[:3]}: {decision}", fill=255)
        tiles.append(tile)
    n = len(files)
    print(f"\n{n} images: {counts['correct']} correct, {counts['wrong']} WRONG, "
          f"{counts['asked']} sent to a human")
    answered = counts["correct"] + counts["wrong"]
    if answered:
        print(f"Accuracy on the answered ones: {counts['correct'] / answered * 100:.1f}%")
    cols = 10
    sheet = Image.new("L", (cols * 98, ((n + cols - 1) // cols) * 118), 0)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 98, (i // cols) * 118))
    sheet.save(RESULTS_DIR / "my_test_set.png")
    print("Saved", RESULTS_DIR / "my_test_set.png")


if __name__ == "__main__":
    main()
