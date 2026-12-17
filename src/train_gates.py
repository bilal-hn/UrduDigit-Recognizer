"""
train_gates.py - STEP 2: train the "accept or ask a human" gates and evaluate.

Run (after train_cnn.py):  python src/train_gates.py

What it does
  1. Loads the CNN predictions: out-of-fold predictions on the DEV set
     (made by CNNs that never saw those images, see train_cnn.py) and the
     final CNN's predictions on the TEST sets:
       - Urdu test = Kaggle test (1,100) + UHaT test (1,414, other writers)
       - not-a-digit test = generated drawings + real Urdu letters
  2. Computes the 4 certainty features for every prediction (features.py).
     Label for the gates: 1 = CNN was wrong, 0 = CNN was right
     (these labels come for free - we know the true digit).
  3. Trains 3 gates on the DEV set (out-of-fold) only:
       (a) ANFIS   - hybrid learning (least squares + gradient descent)
       (b) Threshold - "ask a human if top-1 probability < t"  (no training)
           (the classic baseline; it uses the top-1 probability directly)
       (c) MLP     - a normal small neural network on the same 4 features
  4. On the Urdu TEST set: accuracy on accepted samples vs. % sent to a
     human (the risk-coverage curve), for all three gates.
     On the not-a-digit TEST set: how many non-digits each gate stops.
  5. Saves graphs, membership-function plots and the top fuzzy rules.
"""
import json

import matplotlib
matplotlib.use("Agg")                     # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.neural_network import MLPClassifier

from anfis import ANFIS, MF_NAMES
from cnn import DigitCNN
from config import DEVICE, MODELS_DIR, RESULTS_DIR, SEED
from data import NOT_A_DIGIT
from data_cache import get_data
from features import FEATURE_NAMES, FeatureScaler, certainty_features
from train_cnn import predict_probs

TARGET_ACC = 0.99    # demo operating point: accuracy wanted on the digits we accept
FIXED_THRESHOLD = 0.8     # baseline (b): "ask a human if top-1 probability < 0.8"
REJECT_GRID = np.linspace(0, 0.5, 101)   # 0% .. 50% sent to a human
N_MFS = 3                 # membership functions per input (LOW, MEDIUM, HIGH)
RIDGE = 1e-3              # small regularisation in the least-squares step


# ---------------------------------------------------------------- helpers
def accuracy_vs_rejection(score, wrong, reject_grid=REJECT_GRID):
    """score: higher = more likely wrong.  For each rejection rate r, send the
    r*N samples with the highest score to a human; return accuracy on the rest."""
    order = np.argsort(-score, kind="stable")       # most suspicious first
    n = len(score)
    accs = []
    for r in reject_grid:
        k = int(round(r * n))
        accepted = order[k:]
        accs.append(1 - wrong[accepted].mean() if len(accepted) else 1.0)
    return np.array(accs)


def plot_mfs(anfis, ax_row, title):
    xs = torch.linspace(0, 1, 300).unsqueeze(1).repeat(1, anfis.n_inputs)
    with torch.no_grad():
        mu = anfis.memberships(xs).numpy()          # (300, n_in, n_mfs)
    order = anfis.mf_label_order()
    for i, ax in enumerate(ax_row):
        for rank, mf in enumerate(order[i]):
            ax.plot(xs[:, 0], mu[:, i, mf], label=MF_NAMES[anfis.n_mfs][rank])
        ax.set_title(f"{title}: {anfis.input_names[i]}", fontsize=9)
        ax.set_xlabel("scaled value (0-1)", fontsize=8)
        ax.set_ylim(0, 1.05)
    ax_row[0].set_ylabel("membership")
    ax_row[0].legend(fontsize=7)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    data = get_data()

    # ---------------------------------------------- 1. CNN predictions
    # Gate training data: the OUT-OF-FOLD predictions on the dev set from
    # train_cnn.py (each made by a CNN that never saw that image).
    # Test data: predictions of the final CNN on the untouched test sets.
    def make_set(probs, x, y):
        pred = probs.argmax(1)
        return {"feat": certainty_features(probs, x),                 # 2. features
                "top1": probs.max(1),                                 #    (for the threshold)
                "wrong": (pred != y).astype(np.float32),              #    labels
                "pred": pred}
    dev = data["dev"]
    g = make_set(np.load(MODELS_DIR / "oof_probs.npy"), dev["x"], dev["y"])
    cnn = DigitCNN().to(DEVICE)
    cnn.load_state_dict(torch.load(MODELS_DIR / "cnn.pt", map_location=DEVICE))
    ux = np.concatenate([data["test"]["x"], data["test_uhat"]["x"]])
    uy = np.concatenate([data["test"]["y"], data["test_uhat"]["y"]])
    t = make_set(predict_probs(cnn, ux), ux, uy)                       # Urdu test
    n_kaggle = len(data["test"]["y"])
    neg = data["test_neg"]
    tn = make_set(predict_probs(cnn, neg["x"]), neg["x"], neg["y"])    # not-a-digit test

    report = [
        f"Gate training data (out-of-fold, dev set): {len(g['wrong'])} predictions, "
        f"{int(g['wrong'].sum())} CNN mistakes",
        f"CNN accuracy, Urdu TEST set: {1 - t['wrong'].mean():.4f} "
        f"({int(t['wrong'].sum())} errors / {len(t['wrong'])})  "
        f"[Kaggle part {1 - t['wrong'][:n_kaggle].mean():.4f}, "
        f"UHaT part {1 - t['wrong'][n_kaggle:].mean():.4f}]",
        "",
    ]

    scaler = FeatureScaler().fit(g["feat"])
    xg = torch.from_numpy(scaler.transform(g["feat"]))
    xt = torch.from_numpy(scaler.transform(t["feat"]))
    xn = torch.from_numpy(scaler.transform(tn["feat"]))
    yg = torch.from_numpy(g["wrong"])

    # ---------------------------------------------- 3a. ANFIS
    anfis = ANFIS(n_inputs=4, n_mfs=N_MFS, input_names=FEATURE_NAMES)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    plot_mfs(anfis, axes[0], "BEFORE")
    print("Training ANFIS (hybrid learning) ...")
    history = anfis.fit(xg, yg, epochs=150, lr=0.01, ridge=RIDGE)
    plot_mfs(anfis, axes[1], "AFTER")
    fig.suptitle("ANFIS Gaussian membership functions before / after hybrid training")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "anfis_membership_functions.png", dpi=130)
    plt.close(fig)

    plt.figure(figsize=(5, 3.5))
    plt.plot(history)
    plt.xlabel("epoch")
    plt.ylabel("mean squared error")
    plt.title("ANFIS training error")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "anfis_training_error.png", dpi=130)
    plt.close()

    score_anfis_gate = anfis.predict_wrong_prob(xg).numpy()
    score_anfis_test = anfis.predict_wrong_prob(xt).numpy()

    # ---------------------------------------------- 3b. fixed threshold
    # score = 1 - top-1 probability (low confidence = suspicious)
    score_thr_gate = 1 - g["top1"]
    score_thr_test = 1 - t["top1"]

    # ---------------------------------------------- 3c. MLP on the same features
    mlp = MLPClassifier(hidden_layer_sizes=(16, 16), max_iter=3000, random_state=SEED)
    mlp.fit(xg.numpy(), g["wrong"].astype(int))
    score_mlp_gate = mlp.predict_proba(xg.numpy())[:, 1]
    score_mlp_test = mlp.predict_proba(xt.numpy())[:, 1]

    # ---------------------------------------------- 4. main result graph
    curves = {
        "ANFIS gate": accuracy_vs_rejection(score_anfis_test, t["wrong"]),
        "Fixed threshold (1 - top-1 prob)": accuracy_vs_rejection(score_thr_test, t["wrong"]),
        "MLP gate": accuracy_vs_rejection(score_mlp_test, t["wrong"]),
    }
    plt.figure(figsize=(7, 5))
    for name, accs in curves.items():
        plt.plot(REJECT_GRID * 100, accs * 100, label=name, linewidth=2)
    # the single operating point of "ask if top-1 < 0.8"
    ask = t["top1"] < FIXED_THRESHOLD
    plt.scatter([ask.mean() * 100], [(1 - t["wrong"][~ask].mean()) * 100], color="black",
                zorder=5, label=f"'ask if top-1 < {FIXED_THRESHOLD}'")
    plt.xlabel("% of Urdu test digits sent to a human")
    plt.ylabel("accuracy on accepted samples (%)")
    plt.title(f"Accuracy vs. human workload (Urdu test set, {len(t['wrong'])} digits)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_vs_rejection.png", dpi=130)
    plt.close()

    report.append("Accuracy on accepted TEST samples at different % sent to a human:")
    report.append(f"{'% to human':>10} | " + " | ".join(f"{k[:16]:>16}" for k in curves))
    for r in (0, 0.01, 0.02, 0.05, 0.10, 0.20):
        i = int(np.argmin(np.abs(REJECT_GRID - r)))
        report.append(f"{r * 100:>9.0f}% | " +
                      " | ".join(f"{curves[k][i] * 100:>15.2f}%" for k in curves))
    report.append("")
    report.append("Area under the accuracy-vs-rejection curve, 0-50% (higher = better):")
    for k, accs in curves.items():
        report.append(f"  {k:35s} {np.trapezoid(accs, REJECT_GRID) / 0.5:.5f}")
    report.append("")
    report.append(f"'Ask if top-1 < {FIXED_THRESHOLD}': sends {ask.mean() * 100:.1f}% to a human, "
                  f"accuracy on accepted {(1 - t['wrong'][~ask].mean()) * 100:.2f}%")

    # ---------------------------------------------- operating points
    # Each gate gets its threshold chosen the same way, on the DEV data: the
    # highest cut-off that still gives >= TARGET_ACC accuracy on the accepted
    # dev samples. Then we check what that means on the TEST sets.
    def choose_threshold(score_dev):
        for cut in np.sort(np.unique(score_dev))[::-1]:
            accepted = score_dev < cut
            if accepted.sum() and 1 - g["wrong"][accepted].mean() >= TARGET_ACC:
                return float(cut)
        return 0.5

    gates = {
        "ANFIS gate": (score_anfis_gate, score_anfis_test,
                       anfis.predict_wrong_prob(xn).numpy()),
        "Fixed threshold": (score_thr_gate, score_thr_test, 1 - tn["top1"]),
        "MLP gate": (score_mlp_gate, score_mlp_test, mlp.predict_proba(xn.numpy())[:, 1]),
    }
    report.append("")
    report.append(f"Operating points (threshold chosen on dev data for {TARGET_ACC * 100:.1f}% accuracy):")
    report.append(f"{'gate':>16} | % Urdu digits to human | accuracy on accepted | "
                  f"non-digits stopped")
    thresholds = {}
    for name, (sd, st, sn) in gates.items():
        thr = choose_threshold(sd)
        thresholds[name] = thr
        ask = st >= thr
        # a non-digit is stopped if the CNN says "not a digit" OR the gate asks a human
        stopped = (tn["pred"] == NOT_A_DIGIT) | (sn >= thr)
        report.append(f"{name:>16} | {ask.mean() * 100:21.1f}% | "
                      f"{(1 - t['wrong'][~ask].mean()) * 100:19.2f}% | {stopped.mean() * 100:17.1f}%")
    threshold = thresholds["ANFIS gate"]
    report.append(f"Non-digits stopped by the CNN's 'not a digit' class alone: "
                  f"{(tn['pred'] == NOT_A_DIGIT).mean() * 100:.1f}%")
    for kind in ("generated", "letter", "digit+strokes"):
        m = neg["names"] == kind
        stopped = (tn["pred"][m] == NOT_A_DIGIT) | (gates["ANFIS gate"][2][m] >= threshold)
        report.append(f"  ANFIS system on {kind} non-digits ({m.sum()}): {stopped.mean() * 100:.1f}% stopped")
    report.append(f"ANFIS demo threshold: ask a human if P(wrong) >= {threshold:.3f}")

    # ---------------------------------------------- 5. top fuzzy rules
    # For every rule we measure, on the gate-training data, weighted by how
    # strongly the rule fires on each sample:
    #   used      = average firing strength (how much of the data the rule covers)
    #   P(wrong)  = average ANFIS output where the rule fires (what the rule says)
    #   real rate = actual CNN error rate where the rule fires (the truth)
    with torch.no_grad():
        wn = anfis.firing_strengths(xg).numpy()                  # (N, n_rules)
    support = wn.mean(0)
    w_sum = wn.sum(0) + 1e-12
    rule_says = (wn * score_anfis_gate[:, None]).sum(0) / w_sum
    rule_real = (wn * g["wrong"][:, None]).sum(0) / w_sum

    def decision(p):
        return "likely WRONG -> ask a human" if p >= threshold else "likely right -> accept"

    def rule_line(r):
        return (f"  IF {anfis.rule_text(r)}\n"
                f"     THEN P(wrong) = {rule_says[r]:.2f} -> {decision(rule_says[r])}"
                f"   [covers {support[r] * 100:.1f}% of samples, real CNN error rate there "
                f"{rule_real[r] * 100:.1f}%]")

    report.append("")
    report.append("Top fuzzy rules (most used on the gate-training data):")
    for r in np.argsort(-support)[:6]:
        report.append(rule_line(r))
    report.append("")
    report.append("Riskiest rules (among rules covering at least 0.5% of samples):")
    used = np.where(support >= 0.005)[0]
    for r in used[np.argsort(-rule_says[used])][:4]:
        report.append(rule_line(r))

    text = "\n".join(report)
    print(text)
    (RESULTS_DIR / "gate_results.txt").write_text(text + "\n", encoding="utf-8")

    # ---------------------------------------------- save for the demo app
    torch.save(anfis.state_dict(), MODELS_DIR / "anfis.pt")
    (MODELS_DIR / "gate_config.json").write_text(json.dumps(
        {"scaler": scaler.state(), "threshold": threshold, "n_mfs": N_MFS}, indent=2))
    print("\nSaved models/anfis.pt, models/gate_config.json and graphs in results/")


if __name__ == "__main__":
    main()
