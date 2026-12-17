"""
app.py - Gradio demo: draw (or upload) an Urdu digit.

The app shows one of three answers:
  * the predicted digit with its confidence (ACCEPT),
  * "Not sure - ask a human" (the ANFIS thinks the CNN may be wrong),
  * "This does not look like an Urdu digit" (the CNN's 11th class),
plus the fuzzy rules of the ANFIS that fired.

THE HUMAN STEP: after every reading, a person can give the correct answer
with the buttons ۰-۹ / "not a digit" (when the system asked for a human,
this is the normal next step; otherwise it is a correction). The drawing is
saved to my_test_set/<answer>/ and the decision is logged in
my_test_set/answers.csv. So the demo also collects a real-world test set
(e.g. from classmates) - test it later with:  python src/test_my_drawings.py

Run:  python src/app.py      (or double-click run_demo.bat)
"""
import csv
import json
from datetime import datetime

import gradio as gr
import numpy as np
import torch
from PIL import Image

from anfis import ANFIS
from cnn import DigitCNN
from config import DEVICE, MODELS_DIR, ROOT, URDU_DIGITS
from data import NOT_A_DIGIT
from preprocess import preprocess
from features import FEATURE_NAMES, FeatureScaler, certainty_features

# ---------------------------------------------------------------- load models
cnn = DigitCNN().to(DEVICE)
cnn.load_state_dict(torch.load(MODELS_DIR / "cnn.pt", map_location=DEVICE))
cnn.eval()

gate_cfg = json.loads((MODELS_DIR / "gate_config.json").read_text())
anfis = ANFIS(n_inputs=4, n_mfs=gate_cfg["n_mfs"], input_names=FEATURE_NAMES)
anfis.load_state_dict(torch.load(MODELS_DIR / "anfis.pt", map_location="cpu"))
scaler = FeatureScaler.from_state(gate_cfg["scaler"])
THRESHOLD = gate_cfg["threshold"]

HUMAN_DIR = ROOT / "my_test_set"            # where the human answers are saved
LOG_FILE = HUMAN_DIR / "answers.csv"
LOG_COLUMNS = ["time", "file", "system_decision", "cnn_guess", "p_wrong", "human_answer"]


def to_pil(value):
    """Gradio's sketchpad gives a dict of layers; upload gives an image."""
    if value is None:
        return None
    if isinstance(value, dict):                # Sketchpad / ImageEditor
        value = value.get("composite")
        if value is None:
            return None
    img = value if isinstance(value, Image.Image) else Image.fromarray(np.asarray(value))
    if img.mode in ("RGBA", "LA"):             # transparent background -> white
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))
    return img.convert("L")


def analyse(drawing, upload):
    img = to_pil(upload) if upload is not None else to_pil(drawing)
    if img is None or np.asarray(img).std() < 1:
        return ("### Please draw or upload a digit first.", None, None, None,
                None, gr.Column(visible=False), "", "")

    # 1) same preprocessing as in training
    x = preprocess(img)

    # 2) CNN -> 11 probabilities (digits 0-9 + 'not a digit')
    with torch.no_grad():
        logits = cnn(torch.from_numpy(x)[None, None].to(DEVICE))
        probs = torch.softmax(logits, 1).cpu().numpy()

    # 3) certainty features -> ANFIS -> P(CNN is wrong)
    feats = certainty_features(probs, x[None])
    xs = torch.from_numpy(scaler.transform(feats))
    p_wrong = anfis.predict_wrong_prob(xs).item()

    # 4) decision
    digit = int(probs.argmax())
    conf = float(probs.max())
    if digit == NOT_A_DIGIT:
        decision = "not a digit"
        verdict = (f"## ✋ This does not look like an Urdu digit\n"
                   f"The CNN puts **{conf * 100:.0f}%** on 'not a digit'. "
                   f"Please draw a single digit ۰-۹, or ask a human.")
    elif p_wrong >= THRESHOLD:
        decision = "ask a human"
        verdict = (f"## 🙋 Not sure, ask a human\n"
                   f"The CNN's best guess was **{URDU_DIGITS[digit]}** ({digit}), "
                   f"but the ANFIS estimates a **{p_wrong * 100:.0f}%** chance that it is wrong "
                   f"(limit: {THRESHOLD * 100:.0f}%).")
    else:
        decision = "accept"
        verdict = (f"## ✅ Prediction: <span style='font-size:2.5em'>{URDU_DIGITS[digit]}</span> ({digit})\n"
                   f"CNN confidence: **{conf * 100:.1f}%**, "
                   f"ANFIS P(wrong) = **{p_wrong * 100:.1f}%** (below the {THRESHOLD * 100:.0f}% limit).")

    top_probs = {f"{URDU_DIGITS[i]}  ({i})": float(probs[0, i]) for i in range(10)}
    top_probs["not a digit"] = float(probs[0, NOT_A_DIGIT])

    # 5) which fuzzy rules fired, and how strongly
    with torch.no_grad():
        wn = anfis.firing_strengths(xs)[0].numpy()
        x1 = torch.cat([xs, torch.ones(1, 1)], 1)
        f = (x1 @ anfis.consequents.T)[0].numpy()        # each rule's output for this input
    rules = []
    for r in np.argsort(-wn)[:5]:
        rules.append([f"{wn[r] * 100:.1f}%", f"IF {anfis.rule_text(r)}",
                      f"P(wrong) = {np.clip(f[r], 0, 1):.2f}"])

    feat_table = [[n, f"{v:.3f}", f"{s:.2f}"] for n, v, s in
                  zip(FEATURE_NAMES, feats[0], xs[0].numpy())]
    rules_md = "| strength | rule | says |\n|---|---|---|\n" + \
        "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rules)
    feats_md = "| feature | value | scaled 0-1 |\n|---|---|---|\n" + \
        "\n".join(f"| {a} | {b} | {c} |" for a, b, c in feat_table)
    seen = Image.fromarray((x * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST)

    # 6) the human step: remember this reading until a person answers
    last = {"image": np.asarray(img), "decision": decision,
            "cnn_guess": digit, "p_wrong": p_wrong}
    if decision == "ask a human":
        heading = "## 🙋 Human, please answer: which digit is this?"
    else:
        heading = "### 👤 Human check (optional): was the system wrong? Click the correct answer."
    return (verdict, top_probs, "### Certainty features\n" + feats_md +
            "\n\n### Fuzzy rules that fired most\n" + rules_md, seen,
            last, gr.Column(visible=True), heading, "")


def label_name(answer):
    return "not a digit" if answer == NOT_A_DIGIT else f"{URDU_DIGITS[answer]} ({answer})"


def save_answer(answer, last):
    """A human clicked a button: save the drawing under the correct answer
    and log what the system had decided, so we can see later how often
    ACCEPT was right and how often asking a human was really needed."""
    if last is None:
        return None, "Draw a digit and press **Read digit** first.", stats_text()
    folder = HUMAN_DIR / ("not_a_digit" if answer == NOT_A_DIGIT else str(answer))
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"
    Image.fromarray(last["image"]).save(folder / name)      # the ORIGINAL drawing

    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([datetime.now().isoformat(timespec="seconds"),
                         f"{folder.name}/{name}", last["decision"], last["cnn_guess"],
                         f"{last['p_wrong']:.4f}", answer])

    right = last["cnn_guess"] == answer
    if last["decision"] == "ask a human":
        note = ("the CNN's guess was actually right, so this time asking was not needed."
                if right else "the CNN's guess was WRONG, so asking a human was the right call.")
    elif last["decision"] == "accept":
        note = ("the system accepted it, and you agree." if right
                else "the system accepted a WRONG answer - an error the gate missed.")
    else:
        note = ("the system said 'not a digit', and you agree." if right
                else "the system said 'not a digit', but it was a digit.")
    msg = f"✔ Saved as **{label_name(answer)}** in `my_test_set/{folder.name}/`. {note[0].upper() + note[1:]}"
    return None, msg, stats_text()     # None: each reading can be answered only once


def stats_text():
    """Summary of all human answers so far (read from answers.csv)."""
    if not LOG_FILE.exists():
        return ""
    with open(LOG_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = [f"**Human answers so far: {len(rows)}** (saved in `my_test_set/`)",
             "", "| system said | times | CNN guess was right |", "|---|---|---|"]
    for decision in ("accept", "ask a human", "not a digit"):
        part = [r for r in rows if r["system_decision"] == decision]
        if part:
            ok = sum(r["cnn_guess"] == r["human_answer"] for r in part)
            lines.append(f"| {decision} | {len(part)} | {ok} / {len(part)} |")
    return "\n".join(lines)


with gr.Blocks(title="Urdu Digit Reader + Ask a Human") as demo:
    gr.Markdown("# Urdu Handwritten Digit Reader — with an ANFIS “ask a human” option\n"
                "Draw one Urdu digit (۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹) in black on the white canvas, "
                "or upload a photo, then press **Read digit**. Tip: ۰ is written as a small dot.")
    with gr.Row():
        with gr.Column():
            drawing = gr.Sketchpad(label="Draw here", type="numpy", image_mode="RGBA",
                                   canvas_size=(280, 280),
                                   brush=gr.Brush(default_size=14, colors=["#000000"],
                                                  color_mode="fixed"))
            upload = gr.Image(label="...or upload an image", type="numpy", height=200)
            btn = gr.Button("Read digit", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            probs = gr.Label(label="CNN probabilities", num_top_classes=3)
            seen = gr.Image(label="What the CNN sees (after preprocessing)", height=200)
            # ---- the human step (hidden until a digit has been read)
            with gr.Column(visible=False) as human_box:
                human_heading = gr.Markdown()
                answer_buttons = []
                for row in (range(0, 5), range(5, 10)):
                    with gr.Row():
                        for d in row:
                            answer_buttons.append((d, gr.Button(label_name(d), size="sm", min_width=60)))
                answer_buttons.append((NOT_A_DIGIT, gr.Button("not a digit", size="sm")))
                human_msg = gr.Markdown()
            stats = gr.Markdown(stats_text())
            details = gr.Markdown()

    last = gr.State(None)     # the last reading, waiting for a human answer
    btn.click(analyse, inputs=[drawing, upload],
              outputs=[verdict, probs, details, seen, last, human_box, human_heading, human_msg])

    def make_handler(answer):          # one click function per button
        return lambda state: save_answer(answer, state)

    for answer, button in answer_buttons:
        button.click(make_handler(answer), inputs=[last], outputs=[last, human_msg, stats])

if __name__ == "__main__":
    import os
    on_colab = "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content")
    # On your PC: opens in your browser.  On Colab: gives a public gradio.live link.
    demo.launch(inbrowser=not on_colab, share=on_colab)
