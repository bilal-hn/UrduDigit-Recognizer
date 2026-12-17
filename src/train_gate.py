"""Fit the ANFIS review gate using the CNN's development predictions."""

import json
from pathlib import Path

import numpy as np
import torch

from anfis import ANFIS
from config import DEVICE, SEED
from features import FEATURE_NAMES, FeatureScaler, certainty_features

TARGET_ACCURACY = 0.99
MEMBERSHIPS_PER_FEATURE = 3
EPOCHS = 150
LEARNING_RATE = 0.01
RIDGE = 1e-3


def choose_threshold(scores, wrong):
    """Find the highest observed score whose accepted prefix meets the target."""
    order = np.argsort(scores)
    ranked_scores = scores[order]
    # Each distinct score is a possible cutoff. Ties are all sent to review.
    cutoffs = np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]) + 1
    errors = np.cumsum(wrong[order])[cutoffs - 1]
    accepted_accuracy = 1 - errors / cutoffs
    eligible = cutoffs[accepted_accuracy >= TARGET_ACCURACY]
    return float(ranked_scores[eligible[-1]]) if eligible.size else 0.5


def run_training(dev, output_dir, *, epochs=EPOCHS):
    """Save an app-ready gate and return its training history."""
    output_dir = Path(output_dir)
    labels = dev["y"]
    probabilities = np.load(output_dir / "oof_probs.npy", allow_pickle=False)
    if probabilities.shape != (len(labels), 11) or not len(labels):
        raise ValueError("Expected one out-of-fold probability vector per development image.")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Out-of-fold predictions must be finite, normalized probabilities.")

    wrong = probabilities.argmax(axis=1) != labels
    features = certainty_features(probabilities, dev["x"])
    scaler = FeatureScaler().fit(features)
    inputs = torch.from_numpy(scaler.transform(features)).to(DEVICE)
    targets = torch.from_numpy(wrong.astype(np.float32)).to(DEVICE)

    torch.manual_seed(SEED)
    gate = ANFIS(
        n_inputs=len(FEATURE_NAMES),
        n_mfs=MEMBERSHIPS_PER_FEATURE,
        input_names=FEATURE_NAMES,
    ).to(DEVICE)
    print(f"Training ANFIS on {len(labels):,} out-of-fold predictions using {DEVICE}.")
    mse = gate.fit(inputs, targets, epochs=epochs, lr=LEARNING_RATE, ridge=RIDGE)
    scores = gate.predict_wrong_prob(inputs).cpu().numpy()
    if not np.isfinite(mse).all() or not np.isfinite(scores).all():
        raise RuntimeError("ANFIS training produced non-finite values.")
    threshold = choose_threshold(scores, wrong)

    history = {
        "mse": mse,
        "out_of_fold_samples": len(labels),
        "out_of_fold_errors": int(wrong.sum()),
        "threshold": threshold,
        "device": str(DEVICE),
    }
    config = {"scaler": scaler.state(), "threshold": threshold, "n_mfs": gate.n_mfs}
    torch.save(gate.cpu().state_dict(), output_dir / "anfis.pt")
    (output_dir / "gate_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output_dir / "gate_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return history
