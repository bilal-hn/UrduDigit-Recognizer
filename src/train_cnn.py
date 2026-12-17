"""
train_cnn.py - STEP 1: train the CNN digit reader.

Run:  python src/train_cnn.py
Takes roughly 45 minutes on a laptop CPU, a few minutes on a Colab GPU.

The CNN has 11 outputs: the digits ۰-۹ (0-9) and 10 = "not a digit".

Training happens in two stages (TRANSFER LEARNING):
  Stage 1 - pre-training on 54,000 HODA Persian digits + non-digits.
            Many thousands of writers teach the CNN what handwriting looks
            like in general. Saved as models/cnn_pretrained.pt (reused if it
            exists, so you can re-run step 1 faster).
  Stage 2 - fine-tuning on the Urdu digits (Kaggle + UHaT) + non-digits,
            plus a few HODA images each epoch so the Persian forms of ۴/۶
            are not forgotten.

Stage 2 uses CROSS-FITTING, because the ANFIS must learn what the CNN's
MISTAKES look like, and a mistake only counts on a digit the CNN never saw:
  - the dev set is divided into 4 folds;
  - for each fold k: fine-tune a CNN on the other 3 folds, predict fold k;
  -> every dev image gets an honest "unseen" prediction (out-of-fold).
Finally one CNN is fine-tuned on all 4 folds: it is used for the test sets
and the demo. The test sets are never used for any training.

Saves: models/cnn.pt, models/oof_probs.npy, results/cnn_results.txt
"""
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from cnn import DigitCNN
from config import DEVICE, MODELS_DIR, RESULTS_DIR, SEED
from data import NOT_A_DIGIT, is_original
from data_cache import get_data

BATCH = 64
N_FOLDS = 4
PRETRAIN_EPOCHS, PRETRAIN_LR = 2, 1e-3
FINETUNE_EPOCHS, FINETUNE_LR = 6, 5e-4
HODA_PER_EPOCH = 2000            # HODA images mixed into every fine-tuning epoch

# Random small rotations / shifts / size changes / slants on every pass, so
# the CNN sees new variations of each digit and generalises better.
AUGMENT = transforms.RandomAffine(degrees=12, translate=(0.08, 0.08),
                                  scale=(0.85, 1.1), shear=8)


def train(model, x, y, epochs, lr, name, extra=None):
    """Trains `model` on images x (N,64,64) with labels y.
    extra = (x2, y2): a pool from which HODA_PER_EPOCH random images are
    added to every epoch."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for epoch in range(epochs):
        xe, ye = x, y
        if extra is not None:
            pick = rng.choice(len(extra[1]), HODA_PER_EPOCH, replace=False)
            xe, ye = np.concatenate([x, extra[0][pick]]), np.concatenate([y, extra[1][pick]])
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        perm = torch.randperm(len(ye))
        for i in range(0, len(ye), BATCH):
            idx = perm[i:i + BATCH].numpy()
            xb = AUGMENT(torch.from_numpy(xe[idx]).unsqueeze(1)).to(DEVICE)
            yb = torch.from_numpy(ye[idx]).to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(idx)
        sched.step()
        print(f"  [{name}] epoch {epoch + 1}/{epochs}  loss {loss_sum / total:.4f}  "
              f"train acc {correct / total:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return model


def predict_probs(model, x, batch=256):
    """Softmax probabilities (N, 11) for an array of images (N, 64, 64)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1).to(DEVICE)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def pretrained_model(data):
    path = MODELS_DIR / "cnn_pretrained.pt"
    model = DigitCNN().to(DEVICE)
    if path.exists():
        print("Stage 1: re-using", path.name)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
    else:
        p = data["pretrain"]
        print(f"Stage 1: pre-training on {len(p['y'])} images (HODA + non-digits)")
        train(model, p["x"], p["y"], PRETRAIN_EPOCHS, PRETRAIN_LR, "pretrain")
        torch.save(model.state_dict(), path)
    return model.state_dict()


def main():
    np.random.seed(SEED)
    data = get_data()
    dev = data["dev"]
    hoda = (data["pretrain"]["x"], data["pretrain"]["y"])
    hoda_digits = hoda[1] != NOT_A_DIGIT
    hoda = (hoda[0][hoda_digits], hoda[1][hoda_digits])
    print(f"Device: {DEVICE}.  Dev images: {len(dev['y'])}")

    start_weights = pretrained_model(data)

    def finetuned(mask, name):
        model = DigitCNN().to(DEVICE)
        model.load_state_dict(start_weights)
        return train(model, dev["x"][mask], dev["y"][mask], FINETUNE_EPOCHS, FINETUNE_LR,
                     name, extra=hoda)

    # ---- Stage 2a: cross-fitting -> out-of-fold predictions for every dev image
    oof = np.zeros((len(dev["y"]), 11), dtype=np.float32)
    for k in range(N_FOLDS):
        print(f"\nStage 2: cross-fitting fold {k + 1}/{N_FOLDS}")
        model = finetuned(dev["fold"] != k, f"fold {k + 1}")
        held_out = dev["fold"] == k
        oof[held_out] = predict_probs(model, dev["x"][held_out])
        print(f"  accuracy on held-out fold {k + 1}: "
              f"{(oof[held_out].argmax(1) == dev['y'][held_out]).mean():.4f}")
    np.save(MODELS_DIR / "oof_probs.npy", oof)

    # ---- Stage 2b: the final CNN, fine-tuned on all dev images
    print("\nStage 2: final CNN (all 4 folds)")
    model = finetuned(np.ones(len(dev["y"]), bool), "final")
    torch.save(model.state_dict(), MODELS_DIR / "cnn.pt")

    # ---- results (the test sets were never used for training)
    def acc(name):
        s = data[name]
        pred = predict_probs(model, s["x"]).argmax(1)
        return pred, s["y"], (pred == s["y"]).mean()

    oof_digit = dev["y"] != NOT_A_DIGIT
    lines = [f"Out-of-fold accuracy on dev digits: {(oof.argmax(1) == dev['y'])[oof_digit].mean():.4f}"
             f" ({((oof.argmax(1) != dev['y']) & oof_digit).sum()} mistakes)"]
    pred, y, a = acc("test")
    orig = np.array([is_original(n) for n in data["test"]["names"]])
    lines.append(f"Kaggle Urdu test set: {a:.4f} ({(pred != y).sum()} errors / {len(y)}); "
                 f"original (non-augmented) images only: {(pred[orig] == y[orig]).mean():.4f}")
    pred, y, a = acc("test_uhat")
    lines.append(f"UHaT Urdu test set (other writers): {a:.4f} ({(pred != y).sum()} errors / {len(y)})")
    pred, y, a = acc("hoda_test")
    lines.append(f"HODA Persian test set (digits 1-9): {a:.4f}")
    pred, y, a = acc("test_neg")
    names = data["test_neg"]["names"]
    for kind in ("generated", "letter", "digit+strokes"):
        m = names == kind
        lines.append(f"Not-a-digit test ({kind}, {m.sum()} images): CNN says 'not a digit' "
                     f"for {(pred[m] == NOT_A_DIGIT).mean() * 100:.1f}%")
    print("\n" + "\n".join(lines))
    (RESULTS_DIR / "cnn_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
