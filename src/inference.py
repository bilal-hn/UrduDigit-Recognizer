"""Run the trained CNN and ANFIS and describe their decisions for both demos."""

import base64
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import torch
from PIL import Image

from anfis import ANFIS, MF_NAMES
from cnn import DigitCNN
from config import DEVICE, IMG_SIZE, MODELS_DIR, URDU_DIGITS
from data import NOT_A_DIGIT
from features import FEATURE_NAMES, FeatureScaler, certainty_features
from preprocess import preprocess


CHECKPOINTS = ("cnn.pt", "anfis.pt", "gate_config.json")
LABELS = [{"id": i, "label": label} for i, label in enumerate([*URDU_DIGITS, "not a digit"])]
DECISION_NAMES = {"accept": "accept", "review": "ask a human", "reject": "not a digit"}


class BlankImageError(ValueError):
    pass


@dataclass
class Reading:
    image: Image.Image
    decision: str
    cnn_guess: int
    p_wrong: float


@dataclass
class Prediction:
    reading: Reading
    confidence: float
    scores: list[float]
    threshold: float
    gate_score: float
    processed: Image.Image
    features: list[dict]
    rules: list[dict]

    def as_json(self):
        png = BytesIO()
        self.processed.save(png, format="PNG")
        encoded = base64.b64encode(png.getvalue()).decode("ascii")
        return {
            "decision": self.reading.decision,
            "cnn_guess": self.reading.cnn_guess,
            "confidence": self.confidence,
            "scores": self.scores,
            "p_wrong": self.reading.p_wrong,
            "threshold": self.threshold,
            "gate_score": self.gate_score,
            "processed_image": f"data:image/png;base64,{encoded}",
            "features": self.features,
            "rules": self.rules,
        }


def grayscale(image):
    if "A" in image.getbands() or "transparency" in image.info:
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image.convert("RGBA"))
    return image.convert("L")


def decision_for(cnn_guess, p_wrong, threshold):
    if cnn_guess == NOT_A_DIGIT:
        return "reject"
    if p_wrong >= threshold:
        return "review"
    return "accept"


class DigitRecognizer:
    def __init__(self, run_dir=MODELS_DIR, device=DEVICE):
        artifacts = {name: (run_dir / name).read_bytes() for name in CHECKPOINTS}
        self.artifact_hashes = {name: sha256(value).hexdigest() for name, value in artifacts.items()}
        self.device = device
        self.cnn = DigitCNN().to(device)
        self.cnn.load_state_dict(torch.load(BytesIO(artifacts["cnn.pt"]), map_location=device, weights_only=True))
        self.cnn.eval()

        config = json.loads(artifacts["gate_config.json"])
        self.anfis = ANFIS(n_inputs=len(FEATURE_NAMES), n_mfs=config["n_mfs"], input_names=FEATURE_NAMES)
        self.anfis.load_state_dict(torch.load(BytesIO(artifacts["anfis.pt"]), map_location="cpu", weights_only=True))
        self.anfis.eval()
        self.scaler = FeatureScaler.from_state(config["scaler"])
        self.threshold = float(config["threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("The gate cutoff must be between 0 and 1.")
        if self.scaler.lo.shape != (len(FEATURE_NAMES),) or self.scaler.hi.shape != self.scaler.lo.shape:
            raise ValueError("The gate scaler must contain a range for each certainty feature.")

        self.memberships = self._describe_memberships()
        self.rules = [
            {"id": i, "text": self.anfis.rule_text(i), "membership_ids": memberships}
            for i, memberships in enumerate(self.anfis.rules.tolist())
        ]

    def _describe_memberships(self):
        centers = self.anfis.centres.detach().tolist()
        sigmas = self.anfis.sigmas.detach().clamp(min=self.anfis.min_sigma).tolist()
        labels = MF_NAMES[self.anfis.n_mfs]
        return [
            {"name": name, "memberships": [
                {"id": int(mf), "label": label, "center": centers[i][mf], "sigma": sigmas[i][mf]}
                for label, mf in zip(labels, order)
            ]}
            for i, (name, order) in enumerate(zip(FEATURE_NAMES, self.anfis.mf_label_order()))
        ]

    def describe(self):
        def count(layer):
            return sum(parameter.numel() for parameter in layer.parameters())

        architecture = [{"name": "Grayscale input", "output": f"1 × {IMG_SIZE} × {IMG_SIZE}", "parameters": 0}]
        size = IMG_SIZE
        for block in self.cnn.features[:-1]:
            size //= 2
            convolution = block[0]
            architecture.append({
                "name": "3 × 3 convolution, batch norm, ReLU, max pool",
                "output": f"{convolution.out_channels} × {size} × {size}",
                "parameters": count(block),
            })
        hidden = self.cnn.classifier[0]
        architecture.extend([
            {"name": "Flatten", "output": str(hidden.in_features), "parameters": 0},
            {"name": f"Linear, ReLU, dropout ({self.cnn.classifier[2].p:.0%})",
             "output": str(hidden.out_features), "parameters": count(hidden)},
            {"name": "Linear classification, softmax", "output": str(len(LABELS)), "parameters": count(self.cnn.classifier[-1])},
        ])
        return {
            "cnn": {"parameters": count(self.cnn), "architecture": architecture},
            "anfis": {"threshold": self.threshold, "features": self.memberships, "rule_count": len(self.rules)},
        }

    @torch.no_grad()
    def predict(self, image):
        image = grayscale(image)
        if np.asarray(image).std() < 1:
            raise BlankImageError("Please draw or upload a digit first.")

        processed = preprocess(image)
        if not processed.any():
            raise BlankImageError("No stroke was found in this image.")
        logits = self.cnn(torch.from_numpy(processed)[None, None].to(self.device))
        probs = torch.softmax(logits, 1).cpu().numpy()
        raw = certainty_features(probs, processed[None])
        scaled = self.scaler.transform(raw)
        xs = torch.from_numpy(scaled)
        memberships = self.anfis.memberships(xs)[0].tolist()
        strengths = self.anfis.firing_strengths(xs)[0]
        inputs = torch.cat([xs, torch.ones(1, 1)], dim=1)
        outputs = (inputs @ self.anfis.consequents.T)[0]
        contributions = strengths * outputs
        score = contributions.sum()
        p_wrong = score.clamp(0, 1).item()
        guess = int(probs.argmax())

        return Prediction(
            reading=Reading(image, decision_for(guess, p_wrong, self.threshold), guess, p_wrong),
            confidence=float(probs[0, guess]),
            scores=probs[0].tolist(),
            threshold=self.threshold,
            gate_score=score.item(),
            processed=Image.fromarray((processed * 255).astype(np.uint8)),
            features=[
                {"name": name, "raw": float(raw[0, i]), "scaled": float(scaled[0, i]),
                 "memberships": [{"id": j, "value": value} for j, value in enumerate(memberships[i])]}
                for i, name in enumerate(FEATURE_NAMES)
            ],
            rules=[
                {**self.rules[i], "strength": strengths[i].item(), "output": outputs[i].item(),
                 "contribution": contributions[i].item()}
                for i in torch.argsort(strengths, descending=True, stable=True).tolist()
            ],
        )
