"""
features.py - "certainty features" computed from one CNN prediction.

These 4 numbers are the inputs of the ANFIS (and of the MLP baseline):

  1. top1    - the highest class probability.          High  = confident
  2. margin  - top-1 probability minus top-2 probability. Small = CNN is torn
                                                            between two digits
  3. entropy - how spread out the 11 probabilities are,  High  = uncertain
               scaled to [0, 1] by dividing by log(11).
  4. ink     - fraction of the image covered by ink (stroke pixels).
               After stroke normalisation every stroke has the same width,
               so this measures how much is drawn (stroke length):
               a messy or over-complicated drawing has a lot of ink.

EXPERIMENT (kept in results/experiment_stability_input.txt): we replaced
top1 (0.99 correlated with margin) by a "stability" input - how much the
CNN's answer changes on 16 slightly rotated/shifted copies of the image.
It did NOT help: accuracy vs. rejection got slightly worse (area 0.9888 vs
0.9899) and the drawing that motivated it was still accepted. So we went
back to these 4 features and fixed that problem in the CNN instead
(the "digit + extra strokes" non-digits in negatives.py).
"""
import numpy as np

FEATURE_NAMES = ["top-1 prob", "margin", "entropy", "ink"]


def certainty_features(probs, images):
    """probs: (N, 11) softmax outputs.  images: (N, 64, 64) values in [0, 1].
    Returns an (N, 4) array of raw features."""
    sorted_p = np.sort(probs, axis=1)[:, ::-1]            # descending
    top1 = sorted_p[:, 0]
    margin = sorted_p[:, 0] - sorted_p[:, 1]
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1) / np.log(probs.shape[1])
    ink = (images > 0.5).mean(axis=(1, 2))
    return np.stack([top1, margin, entropy, ink], axis=1).astype(np.float32)


class FeatureScaler:
    """Min-max scaling to [0, 1], fitted on the gate-training data only
    (so no information leaks from the test set). ANFIS MFs live on [0, 1]."""

    def fit(self, f):
        self.lo = f.min(axis=0)
        self.hi = f.max(axis=0)
        return self

    def transform(self, f):
        return np.clip((f - self.lo) / (self.hi - self.lo + 1e-12), 0, 1).astype(np.float32)

    def state(self):
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_state(cls, s):
        obj = cls()
        obj.lo, obj.hi = np.array(s["lo"]), np.array(s["hi"])
        return obj
