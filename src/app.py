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
import gradio as gr
import numpy as np
from PIL import Image

from config import URDU_DIGITS
from data import NOT_A_DIGIT
from feedback import FeedbackStore, FeedbackUnavailableError
from inference import DECISION_NAMES, BlankImageError, DigitRecognizer


recognizer = DigitRecognizer()
feedback = FeedbackStore()


def to_pil(value):
    """Gradio's sketchpad gives a dict of layers; upload gives an image."""
    if isinstance(value, dict):
        value = value.get("composite")
    if value is None or isinstance(value, Image.Image):
        return value
    return Image.fromarray(np.asarray(value))


def analyse(drawing, upload):
    img = to_pil(upload if upload is not None else drawing)
    try:
        if img is None:
            raise BlankImageError("Please draw or upload a digit first.")
        prediction = recognizer.predict(img)
    except BlankImageError as exc:
        return (f"### {exc}", None, None, None, None, gr.Column(visible=False), "", "")

    reading = prediction.reading
    digit = reading.cnn_guess
    if reading.decision == "reject":
        verdict = ("## Decision: Not a digit\n"
                   "The system does not recognise this as a digit. If it is a digit, select the correct label below.")
    elif reading.decision == "review":
        verdict = (f"## Human review needed\n"
                   f"CNN prediction: **{URDU_DIGITS[digit]} ({digit})**. "
                   "Select the correct label below.")
    else:
        verdict = (f"## Prediction: **{URDU_DIGITS[digit]} ({digit})**\n"
                   "**Decision: Accepted.** Select a different label below to correct it.")

    top_probs = {f"{URDU_DIGITS[i]}  ({i})": score for i, score in enumerate(prediction.scores[:10])}
    top_probs["not a digit"] = prediction.scores[NOT_A_DIGIT]
    rules_md = "| strength | rule | says |\n|---|---|---|\n" + "\n".join(
        f"| {rule['strength'] * 100:.1f}% | IF {rule['text']} | "
        f"P(wrong) = {np.clip(rule['output'], 0, 1):.2f} |"
        for rule in prediction.rules[:5]
    )
    feats_md = "| feature | value | scaled 0-1 |\n|---|---|---|\n" + "\n".join(
        f"| {feature['name']} | {feature['raw']:.3f} | {feature['scaled']:.2f} |"
        for feature in prediction.features
    )
    seen = prediction.processed.resize((192, 192), Image.NEAREST)

    if reading.decision == "review":
        heading = "### Choose the correct label"
    else:
        heading = "### Correct this result (optional)"
    details_md = (f"### CNN prediction and risk\n"
                  f"Prediction: **{label_name(digit)}** · Confidence: **{prediction.confidence * 100:.1f}%** · "
                  f"Estimated chance of error: **{reading.p_wrong * 100:.1f}%** "
                  f"(human review at **{prediction.threshold * 100:.1f}%** or higher).\n\n"
                  f"### Certainty features\n{feats_md}"
                  "\n\n### ANFIS rules used\n" + rules_md)
    last = feedback.add(reading)
    return (verdict, top_probs, details_md, seen, last, gr.Column(visible=True), heading, "")


def label_name(answer):
    return "not a digit" if answer == NOT_A_DIGIT else f"{URDU_DIGITS[answer]} ({answer})"


def save_answer(answer, last):
    if last is None:
        return None, "Draw a digit and press **Read digit** first.", stats_text()
    try:
        result = feedback.save(last, answer)
    except FeedbackUnavailableError as exc:
        return None, str(exc), stats_text()
    return None, result["message"], stats_text(result["feedback"])


def stats_text(summary=None):
    """Summary of all human answers so far (read from answers.csv)."""
    summary = feedback.summary() if summary is None else summary
    if not summary["total"]:
        return ""
    lines = [f"**Human answers so far: {summary['total']}** (saved in `{feedback.directory.name}/`)",
             "", "| system said | times | CNN guess was right |", "|---|---|---|"]
    for row in summary["decisions"]:
        if row["count"]:
            name = DECISION_NAMES[row["decision"]]
            lines.append(f"| {name} | {row['count']} | {row['correct']} / {row['count']} |")
    return "\n".join(lines)


with gr.Blocks(title="Urdu Digit Reader",
               css="#app-shell { max-width: 980px; margin: 0 auto; }") as demo:
    with gr.Column(elem_id="app-shell"):
        gr.Markdown("# Urdu Handwritten Digit Reader\n"
                    "Draw one Urdu digit (۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹) or upload an image, then select **Read digit**. "
                    "Write ۰ as a small dot.")
        drawing = gr.Sketchpad(label="Draw here", type="numpy", image_mode="RGBA",
                               canvas_size=(240, 240),
                               brush=gr.Brush(default_size=14, colors=["#000000"],
                                              color_mode="fixed"))
        upload = gr.Image(label="Or upload an image", type="numpy", height=160)
        btn = gr.Button("Read digit", variant="primary")

        # Keep the prediction and review action together, before model diagnostics.
        verdict = gr.Markdown()
        with gr.Column(visible=False) as human_box:
            human_heading = gr.Markdown()
            answer_buttons = []
            for row in (range(0, 5), range(5, 10)):
                with gr.Row():
                    for d in row:
                        answer_buttons.append((d, gr.Button(label_name(d), size="sm", min_width=60)))
            answer_buttons.append((NOT_A_DIGIT, gr.Button("not a digit", size="sm")))
            human_msg = gr.Markdown()
        gr.Markdown("### Model details")
        details = gr.Markdown()
        probs = gr.Label(label="Top CNN predictions", num_top_classes=3)
        seen = gr.Image(label="Processed image used by the CNN", height=180)
        stats = gr.Markdown(stats_text())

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
