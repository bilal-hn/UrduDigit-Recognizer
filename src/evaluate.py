"""Evaluate the frozen digit classifier and review gate on held-out inputs."""

import json
from pathlib import Path

import numpy as np
import torch

from anfis import ANFIS
from cnn import DigitCNN
from data import NOT_A_DIGIT, is_original
from features import FEATURE_NAMES, FeatureScaler, certainty_features
from train_cnn import predict_probs

N_CLASSES = NOT_A_DIGIT + 1
DIGIT_SPLITS = ("test", "test_uhat", "hoda_test")


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def cnn_summary(correct):
    n, n_correct = len(correct), int(correct.sum())
    return {"n": n, "cnn_correct": n_correct, "cnn_accuracy": rate(n_correct, n)}


def gate_decisions(predictions, scores, threshold):
    cnn_non_digit = predictions == NOT_A_DIGIT
    referred = ~cnn_non_digit & (scores >= threshold)
    accepted = ~(cnn_non_digit | referred)
    return accepted, referred, cnn_non_digit


def decision_summary(decisions):
    accepted, referred, cnn_non_digit = decisions
    return {
        "n": len(accepted),
        "accepted": int(accepted.sum()),
        "referred": int(referred.sum()),
        "cnn_non_digit": int(cnn_non_digit.sum()),
    }


def accuracy_at_budgets(scores, correct, keep):
    """Rank lowest risk first and average over tied cases at a budget edge."""
    order = np.argsort(scores)
    _, group_sizes = np.unique(scores[order], return_counts=True)
    ends = np.cumsum(group_sizes)
    correct_at_ends = np.cumsum(correct[order])[ends - 1]
    expected_correct = np.interp(keep, np.r_[0, ends], np.r_[0, correct_at_ends])
    return (expected_correct / keep).tolist()


def review_curves(probabilities, scores, correct, cnn_non_digit):
    """Compare the rankings at matched review budgets without fitting cutoffs."""
    candidates = ~cnn_non_digit
    n_candidates = int(candidates.sum())
    if not n_candidates:
        return {key: [] for key in ("review_rate", "coverage", "anfis_accuracy", "confidence_accuracy")}

    n = len(probabilities)
    max_referred = min(n // 2, n_candidates - 1)
    budgets = np.unique(np.rint(np.linspace(0, max_referred, 101)).astype(int))
    keep = n_candidates - budgets
    confidence_risk = 1 - probabilities[candidates].max(axis=1)
    return {
        "review_rate": (budgets / n).tolist(),
        "coverage": (keep / n).tolist(),
        "anfis_accuracy": accuracy_at_budgets(scores[candidates], correct[candidates], keep),
        "confidence_accuracy": accuracy_at_budgets(confidence_risk, correct[candidates], keep),
    }


@torch.inference_mode()
def run_evaluation(data, run_dir, *, device):
    """Return a JSON-ready report for the three digit sets and the non-digit set."""
    run_dir = Path(run_dir)
    device = torch.device(device)
    config = json.loads((run_dir / "gate_config.json").read_text(encoding="utf-8"))
    scaler = FeatureScaler.from_state(config["scaler"])
    threshold = float(config["threshold"])

    cnn = DigitCNN().to(device)
    cnn.load_state_dict(torch.load(run_dir / "cnn.pt", map_location=device, weights_only=True))
    # Use the same CPU gate as the Gradio app, including decisions at its cutoff.
    gate_device = torch.device("cpu")
    gate = ANFIS(n_inputs=len(FEATURE_NAMES), n_mfs=config["n_mfs"], input_names=FEATURE_NAMES)
    gate.to(gate_device).eval()
    gate.load_state_dict(torch.load(run_dir / "anfis.pt", map_location=gate_device, weights_only=True))

    def gate_scores(probabilities, images):
        features = scaler.transform(certainty_features(probabilities, images))
        return gate.predict_wrong_prob(torch.from_numpy(features)).numpy()

    probabilities = {
        name: predict_probs(cnn, data[name]["x"], device=device)
        for name in (*DIGIT_SPLITS, "test_neg")
    }
    correct = {name: probabilities[name].argmax(axis=1) == data[name]["y"] for name in DIGIT_SPLITS}
    datasets = {name: cnn_summary(correct[name]) for name in DIGIT_SPLITS}
    originals = np.array([is_original(name) for name in data["test"]["names"]], dtype=bool)
    datasets["kaggle_originals"] = cnn_summary(correct["test"][originals])

    urdu_probs = np.concatenate([probabilities[name] for name in DIGIT_SPLITS[:2]])
    urdu_labels = np.concatenate([data[name]["y"] for name in DIGIT_SPLITS[:2]])
    urdu_predictions = urdu_probs.argmax(axis=1)
    urdu_correct = urdu_predictions == urdu_labels
    datasets["urdu_combined"] = cnn_summary(urdu_correct)
    urdu_scores = np.concatenate([
        gate_scores(probabilities[name], data[name]["x"]) for name in DIGIT_SPLITS[:2]
    ])
    urdu_decisions = gate_decisions(urdu_predictions, urdu_scores, threshold)
    urdu_gate = decision_summary(urdu_decisions)
    urdu_gate["accepted_correct"] = int(urdu_correct[urdu_decisions[0]].sum())
    urdu_gate["accepted_accuracy"] = rate(urdu_gate["accepted_correct"], urdu_gate["accepted"])
    urdu_gate["acceptance_rate"] = rate(urdu_gate["accepted"], urdu_gate["n"])
    urdu_gate["referral_rate"] = rate(urdu_gate["referred"], urdu_gate["n"])

    neg = data["test_neg"]
    neg_probs = probabilities["test_neg"]
    neg_decisions = gate_decisions(neg_probs.argmax(axis=1), gate_scores(neg_probs, neg["x"]), threshold)
    non_digits = {"all": decision_summary(neg_decisions)}
    for kind in np.unique(neg["names"]):
        mask = neg["names"] == kind
        non_digits[str(kind)] = decision_summary(tuple(outcome[mask] for outcome in neg_decisions))
    for group in non_digits.values():
        group["false_accept_rate"] = rate(group["accepted"], group["n"])

    confusion = np.bincount(
        urdu_labels * N_CLASSES + urdu_predictions, minlength=NOT_A_DIGIT * N_CLASSES,
    ).reshape(NOT_A_DIGIT, N_CLASSES)
    return {
        "device": str(device),
        "gate_device": str(gate_device),
        "threshold": threshold,
        "datasets": datasets,
        "urdu_gate": urdu_gate,
        "non_digits": non_digits,
        "confusion_matrix": confusion.tolist(),
        "review_curves": review_curves(urdu_probs, urdu_scores, urdu_correct, urdu_decisions[2]),
    }
