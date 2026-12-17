"""Pretrain DigitCNN, cross-fit the development folds, and train the final CNN."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from cnn import DigitCNN
from config import DEVICE, ROOT, SEED
from data import NOT_A_DIGIT

BATCH = 64
N_FOLDS = 4
PRETRAIN_EPOCHS, PRETRAIN_LR = 2, 1e-3
FINETUNE_EPOCHS, FINETUNE_LR = 6, 5e-4
HODA_PER_EPOCH = 2000            # HODA images mixed into every fine-tuning epoch

# Random small rotations / shifts / size changes / slants on every pass, so
# the CNN sees new variations of each digit and generalises better.
AUGMENT = transforms.RandomAffine(degrees=12, translate=(0.08, 0.08),
                                  scale=(0.85, 1.1), shear=8)


def train(model, x, y, epochs, lr, name, extra=None, *, device=DEVICE, history=None):
    """Trains `model` on images x (N,64,64) with labels y.
    extra = (x2, y2): a pool from which HODA_PER_EPOCH random images are
    added to every epoch. An optional history list receives each epoch's metrics."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for epoch in range(epochs):
        xe, ye = x, y
        if extra is not None:
            pick = rng.choice(len(extra[1]), min(HODA_PER_EPOCH, len(extra[1])), replace=False)
            xe, ye = np.concatenate([x, extra[0][pick]]), np.concatenate([y, extra[1][pick]])
        model.train()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        learning_rate = opt.param_groups[0]["lr"]
        perm = torch.randperm(len(ye))
        for i in range(0, len(ye), BATCH):
            idx = perm[i:i + BATCH].numpy()
            xb = AUGMENT(torch.from_numpy(xe[idx]).unsqueeze(1).to(device))
            yb = torch.from_numpy(ye[idx]).to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            totals[0] += loss.detach() * len(idx)
            totals[1] += (logits.argmax(1) == yb).sum()
        sched.step()
        loss_sum, correct = totals.tolist()
        metrics = {
            "epoch": epoch + 1,
            "loss": loss_sum / len(ye),
            "accuracy": correct / len(ye),
            "learning_rate": learning_rate,
            "elapsed_seconds": time.perf_counter() - start,
        }
        if history is not None:
            history.append(metrics)
        print(f"  [{name}] epoch {epoch + 1}/{epochs}  loss {metrics['loss']:.4f}  "
              f"train acc {metrics['accuracy']:.4f}  ({metrics['elapsed_seconds']:.0f}s)", flush=True)
    return model


def predict_probs(model, x, batch=256, *, device=DEVICE):
    """Softmax probabilities (N, 11) for an array of images (N, 64, 64)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1).to(device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def save_array(path, array):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array)
    temporary.replace(path)


def save_weights(path, weights):
    temporary = path.with_suffix(".tmp")
    torch.save(weights, temporary)
    temporary.replace(path)


def training_fingerprint(data):
    """Identify the exact input arrays and development row order used by a run."""
    digest = hashlib.sha256()
    for split, keys in (("pretrain", ("x", "y")), ("dev", ("x", "y", "fold"))):
        for key in keys:
            array = np.ascontiguousarray(data[split][key])
            digest.update(f"{split}/{key}/{array.dtype}/{array.shape}\n".encode())
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def run_training(data, output_dir, *, device=DEVICE, resume=False):
    """Train from fresh weights or resume completed phases from the same run."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    history_path = directory / "cnn_history.json"
    device = torch.device(device)
    dev = data["dev"]
    pretrain = data["pretrain"]
    if set(dev["fold"]) != set(range(N_FOLDS)):
        raise ValueError(f"Expected development rows in each of folds 0 through {N_FOLDS - 1}.")

    metadata = {
        "seed": SEED,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "data_fingerprint": training_fingerprint(data),
        "batch_size": BATCH,
        "n_folds": N_FOLDS,
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "pretrain_lr": PRETRAIN_LR,
        "finetune_epochs": FINETUNE_EPOCHS,
        "finetune_lr": FINETUNE_LR,
        "hoda_per_epoch": HODA_PER_EPOCH,
    }
    if history_path.exists():
        if not resume:
            raise FileExistsError(f"{history_path} exists. Choose a new run directory or enable resume.")
        history = json.loads(history_path.read_text(encoding="utf-8"))
        for key, value in metadata.items():
            if history.get(key) != value:
                raise ValueError(f"Cannot resume with a different {key}. Choose a new run directory.")
    else:
        if any((directory / name).exists() for name in ("cnn_pretrained.pt", "cnn.pt", "oof_probs.npy")):
            raise FileExistsError(f"Choose a fresh run directory. Existing CNN artifacts in {directory} have no history.")
        history = {**metadata, "phases": {}}

    phases = history["phases"]

    def save_history():
        temporary = history_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        temporary.replace(history_path)

    save_history()
    print(f"Device: {device} ({metadata['device_name']}). Development images: {len(dev['y'])}", flush=True)
    pretrained_path = directory / "cnn_pretrained.pt"
    if "pretrain" not in phases:
        print(f"\nPretraining from random weights on {len(pretrain['y'])} images.", flush=True)
        torch.manual_seed(SEED)
        model = DigitCNN().to(device)
        epochs = []
        train(model, pretrain["x"], pretrain["y"], PRETRAIN_EPOCHS, PRETRAIN_LR,
              "pretrain", device=device, history=epochs)
        save_weights(pretrained_path, model.state_dict())
        phases["pretrain"] = {"epochs": epochs}
        save_history()
    else:
        print("Resuming after completed pretraining.", flush=True)

    start_weights = torch.load(pretrained_path, map_location=device, weights_only=True)
    hoda_digits = pretrain["y"] != NOT_A_DIGIT
    hoda = (pretrain["x"][hoda_digits], pretrain["y"][hoda_digits])

    def finetune(x, y, phase, epochs):
        model = DigitCNN().to(device)
        model.load_state_dict(start_weights)
        return train(model, x, y, FINETUNE_EPOCHS, FINETUNE_LR, phase,
                     extra=hoda, device=device, history=epochs)

    folds_dir = directory / "cnn_folds"
    folds_dir.mkdir(exist_ok=True)
    oof = np.zeros((len(dev["y"]), 11), dtype=np.float32)
    for k in range(N_FOLDS):
        phase = f"fold_{k + 1}"
        predictions_path = folds_dir / f"{phase}.npy"
        held_out = dev["fold"] == k
        if phase in phases:
            print(f"Resuming after completed fold {k + 1}.", flush=True)
            oof[held_out] = np.load(predictions_path, allow_pickle=False)
            continue
        print(f"\nCross-fitting fold {k + 1}/{N_FOLDS}.", flush=True)
        epochs = []
        model = finetune(dev["x"][~held_out], dev["y"][~held_out], phase, epochs)
        probabilities = predict_probs(model, dev["x"][held_out], device=device)
        oof[held_out] = probabilities
        accuracy = float((probabilities.argmax(1) == dev["y"][held_out]).mean())
        print(f"  Held-out development accuracy: {accuracy:.2%}", flush=True)
        save_array(predictions_path, probabilities)
        phases[phase] = {"epochs": epochs, "held_out_accuracy": accuracy}
        save_history()

    save_array(directory / "oof_probs.npy", oof)
    final_path = directory / "cnn.pt"
    if "final" not in phases:
        print(f"\nFine-tuning the final CNN on all {N_FOLDS} development folds.", flush=True)
        epochs = []
        model = finetune(dev["x"], dev["y"], "final", epochs)
        save_weights(final_path, model.state_dict())
        phases["final"] = {"epochs": epochs}
        save_history()
    elif not final_path.is_file():
        raise FileNotFoundError(final_path)
    return history


def main():
    from data_cache import get_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "training")
    parser.add_argument("--resume", action="store_true", help="Resume completed phases from the same run.")
    args = parser.parse_args()
    run_training(get_data(include_test=False), args.output_dir, resume=args.resume)


if __name__ == "__main__":
    main()
