# Urdu Handwritten Digit Reader with "Ask a Human" (ANFIS reject option)

A CNN reads handwritten Urdu digits (۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹).
An **ANFIS** (first-order Sugeno fuzzy system trained with Jang's hybrid
learning rule) looks at how *certain* the CNN is and decides:
**ACCEPT** the CNN's answer, or **"Not sure — ask a human"**.
The CNN also has an 11th class, **"not a digit"**, for letters and scribbles.

```
image ─► preprocessing ─► CNN ─► 11 probabilities ─► 4 certainty features ─► ANFIS ─► P(CNN wrong)
         (stroke             (0-9 + "not a digit")   top-1, margin,                       │
          normalisation)                             entropy, ink                         ▼
   CNN says "not a digit"            → NOT A DIGIT (ask a human)
   else P(wrong) ≥ threshold         → ASK A HUMAN
   else                              → ACCEPT the digit
```

## Quick start: run the demo without training

The **trained models are already in this repository** (`models/`), so you do not need to train
anything to run the demo. Pick one of the two ways.

### Option A: Google Colab (nothing to install)

1. Open the notebook in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ammarthedesigner309-hub/urdu-handwritten-digit-reader/blob/main/colab_run.ipynb)
2. Run cells **1, 2, 4 and 5** (▶ button on each). **Skip cell 3**: that is the training.
3. Cell 5 prints a link like `https://xxxx.gradio.live`. Open it and draw a digit.
4. If no link appears, stop cell 5 and run the backup cell 6.

### Option B: Windows PC

1. Install [Python 3.11 or 3.12](https://www.python.org/downloads/) (tick **"Add python.exe to PATH"**)
   and [Git](https://git-scm.com/download/win), if you don't have them.
2. Get the project (in cmd), or use *Code → Download ZIP* on GitHub and unzip it:
   ```bat
   git clone https://github.com/ammarthedesigner309-hub/urdu-handwritten-digit-reader.git
   cd urdu-handwritten-digit-reader
   ```
3. Double-click **`setup.bat`** once. It installs the packages into a `.venv` folder (about 1 GB
   download, 5–10 minutes).
4. Double-click **`run_demo.bat`**. After 20–30 seconds the demo opens in your browser at
   http://127.0.0.1:7860. Keep the black window open; close it to stop the demo.

### Retraining (optional)

Only if you want to train the models yourself (it overwrites `models/` and `results/`):

* **Windows:** double-click `train_all.bat`. It downloads the datasets (~60 MB) and trains.
  About **40–50 minutes** on a laptop CPU. Pre-training is skipped while
  `models/cnn_pretrained.pt` exists; delete that file to train completely from scratch
  (+8 minutes).
* **Colab:** also run cell 3. With a GPU runtime it is much faster.

The datasets are **not** in this repository (the UHaT licence does not allow redistributing them);
`src/download_data.py` downloads them from their original sources.

## Version 2: what changed and why

Version 1 did well on its own test set (98.1 %) but badly on real drawings in the demo.
We tested it and found three causes:

| Problem in v1 | Evidence | Fix in v2 |
|---|---|---|
| **Too little and too uniform data**: 500 real digits, every image drawn with the same thick pen | v1 got **55 %** on UHaT, an Urdu test set written by *other people* | + **UHaT** (6,606 Urdu training digits, 900+ writers) + **HODA** (60,000 Persian digits) for pre-training |
| **Thin pencil vs. thick pen**: a thin demo stroke looked nothing like the training images | the preprocessed images in the demo were faint and thin | **stroke normalisation**: every stroke is thinned to its centre line and redrawn with the same 5-px pen |
| **Always answers**: letters, scribbles, T, Z… were read as digits, often with > 90 % confidence | **72.9 %** of 1,000 non-digit drawings were accepted as a digit | 11th class **"not a digit"**, trained on real Urdu letters (UHaT) and generated shapes |

The ANFIS cannot fix the third problem by itself: it only sees the CNN's confidence, and on a
non-digit the CNN was *confidently* wrong. Softmax confidence is known to be unreliable on
inputs unlike the training data (out-of-distribution), so we added the 11th class.

**Later fix: "digit + extra strokes".** In the demo, an "a" drawn inside a big Λ was still read as
۵ with 99 % confidence and ACCEPTED. The "not a digit" class only knew letters and scribbles, not
drawings that *contain* something digit-like. We first tried a gate-side fix (see *Experiment*
below); it did not help. The fix that worked was in the CNN: a new kind of training non-digit,
**a real digit with extra strokes** (a Λ / triangle / circle / box drawn around it or touching
it, lines through it, a second digit next to it, or a scribble beside it; see `negatives.py`).
On 1,000 such test drawings the CNN now catches **98.0 %** (before: 65.3 %).

**Later fix: the dot (۰).** Every blob becomes the same "dot" picture. Some of Kaggle's
augmented copies are shrunk so much that a ۹, ۸ or ۴ became that same dot, so 7 % of the
dot pictures in training were *not* ۰, and the gate sent every dot to a human. Two fixes in
`preprocess.py` / `data.py`: a dot must be roughly round (length ≤ 2 × width), and training
images that still become the dot without being ۰ are removed (45 dev + 5 pre-training images;
the test sets are left untouched). Now a dot is read as ۰ with 99.9 % and accepted.

## Datasets

| Dataset | What | Used for | Licence / citation |
|---|---|---|---|
| [Urdu Digits Dataset](https://www.kaggle.com/datasets/muhammadhammadev/urdu-digits-dataset) (M. Hammad, Kaggle) | 500 Urdu digits + 10 augmented copies each, 64×64 | fine-tune + test | CC0 |
| [UHaT](https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset) (H. Ali et al.) | Urdu digits (6,606 train / 1,414 test) + Urdu letters, 900+ writers | fine-tune + test; letters → "not a digit" | **research/educational use only, do not redistribute, must cite:** Ali, H., Ullah, A., Iqbal, T. & Khattak, S., "Pioneer dataset and automatic recognition of Urdu handwritten characters using a deep autoencoder and convolutional neural network", *SN Applied Sciences* 2, 152 (2020) |
| [HODA](https://github.com/amir-saniyan/HodaDatasetReader) (Khosravi & Kabir) | 80,000 Persian digits | pre-training (digits 1–9) | cite: Khosravi, H. & Kabir, E., "Introducing a very large dataset of handwritten Farsi digits and a study on their varieties", *Pattern Recognition Letters* 28, 2007 |
| generated shapes (`src/negatives.py`) | T, Z, X, stars, spirals, scribbles…; real digits + extra strokes | "not a digit" | made by us |

* **HODA zeros are dropped**: Persian ۰ is written as a dot like the Urdu one, but HODA scans
  it as a tiny blob, and that conflicts with the way we draw ۰.
* **The Persian ۴ ۵ ۶ ۷ differ from the Urdu ones**, so HODA is only used for *pre-training*.
  Fine-tuning on Urdu data (with some HODA mixed in) teaches the Urdu shapes. We also checked
  **PMU-UD** (UCI) and did **not** use it: it uses the Arabic shapes ٤ ٥ ٦, which clash with the
  Urdu ones.
* **Split by base image**: the Kaggle set stores each digit with its 10 augmented copies. All copies
  stay in the same split, so the test set never contains a copy of a training digit.

## Project files

| File | What it does |
|---|---|
| `src/config.py` | All paths and settings (relative paths, auto GPU/CPU → works on Windows and Colab) |
| `src/download_data.py` | Downloads + unzips Kaggle Urdu, UHaT and HODA (~60 MB, no login needed) |
| `src/preprocess.py` | **Preprocessing + stroke normalisation**, used in training *and* in the app |
| `src/hoda.py` | Reader for HODA's `.cdb` file format |
| `src/negatives.py` | Generates the "not a digit" drawings |
| `src/data.py` | Loads all datasets and makes the splits |
| `src/data_cache.py` | Saves the preprocessed images to `data/processed_v4.npz` (first run ~7 min) |
| `src/cnn.py` | The CNN architecture |
| `src/train_cnn.py` | **Step 1**: pre-train on HODA, fine-tune with 4-fold cross-fitting, test |
| `src/features.py` | The 4 certainty features + scaling |
| `src/anfis.py` | **ANFIS from scratch**: 5 layers + hybrid learning |
| `src/train_gates.py` | **Step 2**: trains the ANFIS / threshold / MLP gates; all graphs and rules |
| `src/app.py` | Gradio demo, with the human answer step that saves to `my_test_set/` |
| `src/test_my_drawings.py` | Tests the whole system on your own images (e.g. from classmates) |
| `setup.bat`, `train_all.bat`, `run_demo.bat` | One-click Windows scripts |
| `colab_run.ipynb` | Runs the demo (or everything) on Google Colab |
| `models/` | The trained models: `cnn.pt`, `anfis.pt`, `gate_config.json` (+ `cnn_pretrained.pt`, `oof_probs.npy` used when retraining) |
| `models/v1/`, `results/v1_baseline.txt` | The old version, kept for the before/after comparison |

## How to run (Windows, cmd, step by step)

**First time only:** double-click `setup.bat` (see *Quick start*). It uses
[uv](https://docs.astral.sh/uv/) if installed, otherwise Python + pip.

**Train (optional)**, or double-click `train_all.bat`. On a laptop CPU, step 1 takes about **50 minutes**
(7 min to preprocess the data the first time, 8 min of pre-training, 5 fine-tunings of ~5 min
each). Step 2 takes about 1 minute:

```bat
.venv\Scripts\python.exe src\download_data.py
.venv\Scripts\python.exe src\train_cnn.py
.venv\Scripts\python.exe src\train_gates.py
```

**Demo**: double-click `run_demo.bat`, or:

```bat
.venv\Scripts\python.exe src\app.py
```

**How to use the demo:** click the brush icon on the left of the canvas, draw one digit and press
**Read digit**. The bin icon at the top clears the canvas. If a red *Error* box appears right
after you draw, press **Read digit** again (Gradio sometimes reads the canvas before it has
finished saving it). Close the black window to stop the app.

**The human step:** after every reading, a panel with buttons **۰ … ۹** and **not a digit** appears.
* If the system said **"Not sure, ask a human"**, the heading asks *"Human, please answer: which
  digit is this?"*. You (the human) click the correct answer.
* After an ACCEPT or "not a digit", the same buttons are optional: use them to correct a wrong
  answer (or to confirm a right one).

Each click saves the drawing as it was drawn into `my_test_set\<answer>\` and adds a line to
`my_test_set\answers.csv` (what the system decided, the CNN's guess, P(wrong), the human answer).
The app then says whether asking was really needed, and keeps a running table:
*when the system accepted, how often was the CNN right? When it asked a human, how often was the
CNN wrong?* Let classmates draw digits in the demo and you collect a **real-world test set**.

**Your own test set:** the folder filled by the human step can be tested directly. You can also put images in `my_test_set\0\`, `my_test_set\1\` … `my_test_set\9\`
(and optionally `my_test_set\not_a_digit\`), then:

```bat
.venv\Scripts\python.exe src\test_my_drawings.py
```

## How to run on Google Colab

Open `colab_run.ipynb` with the *Open in Colab* button in the Quick start. Cell 1 clones this
repository (code + trained models) into Colab.

* **Demo only:** run cells 1, 2, 4 and 5 (skip cell 3, the training). This takes about 2 minutes.
  Cell 5 prints a public `https://....gradio.live` link. If no link appears, use backup cell 6.
* **Full retrain:** also run cell 3. It downloads the data inside Colab; with a GPU runtime it is
  much faster than a laptop. Do not save the downloaded data anywhere public: the UHaT licence does
  not allow sharing it.

Colab forgets everything when the session ends, so the drawings saved by the human step on Colab
are lost then.

## Outputs (in `results/`)

* `cnn_results.txt`: CNN accuracy on every test set, and how many non-digits it catches
* `gate_results.txt`: comparison table, operating points, top fuzzy rules in plain English
* `accuracy_vs_rejection.png`: **main result graph**
* `anfis_membership_functions.png`: membership functions before and after training
* `anfis_training_error.png`: ANFIS MSE per epoch

## Results (v2, CPU, seed 42)

### CNN

| Test set | v1 | **v2** |
|---|---|---|
| Kaggle Urdu test (1,100 images, 100 base digits) | 98.09 % | **97.91 %** (99.0 % on the 100 originals) |
| UHaT Urdu test (1,414 digits, other writers) | 55.16 % | **95.33 %** |
| HODA Persian test (digits 1–9) | – | 96.32 % |
| non-digits caught: generated shapes (1,000) | 27 % *(by the gate)* | **89.6 %** by the CNN alone |
| non-digits caught: Urdu letters (2,587) | – | **98.3 %** by the CNN alone |
| non-digits caught: digit + extra strokes (1,000) | – | **98.0 %** by the CNN alone |

The Kaggle score stays the same, but the model now works for **other writers** (55 % → 95 %).
That is the number that matters for the demo. (Between our retraining runs these numbers moved
by about ±0.5 %, so differences that small are noise.)

### Main result: accuracy vs. % sent to a human

Urdu test set: Kaggle + UHaT, **2,514 digits**, 89 CNN errors. The gates were trained on 16,661
out-of-fold predictions (756 CNN mistakes).

| % sent to a human | ANFIS gate | Fixed threshold (1 − top-1) | MLP gate |
|---|---|---|---|
| 0 % | 96.46 % | 96.46 % | 96.46 % |
| 1 % | 96.79 % | 96.91 % | **96.95 %** |
| 2 % | 97.28 % | 97.28 % | 97.28 % |
| 5 % | 98.07 % | 98.16 % | **98.20 %** |
| 10 % | 98.81 % | **98.85 %** | **98.85 %** |
| 20 % | **99.10 %** | 99.06 % | 99.06 % |
| area under curve, 0–50 % | 0.98895 | 0.98940 | **0.99007** |

"Ask if top-1 < 0.8" sends 6.2 % to a human and gives 98.39 % on the accepted ones.

**Operating points.** Each gate's threshold was chosen on the dev data to reach 99 % accuracy on
the accepted digits, then checked on the test set:

| Gate | % of Urdu digits sent to a human | accuracy on accepted | non-digits stopped |
|---|---|---|---|
| **ANFIS** (demo: ask if P(wrong) ≥ 0.086) | **9.0 %** | 98.69 % | 99.5 % |
| Fixed threshold | 9.2 % | 98.82 % | 99.5 % |
| MLP | 9.2 % | 98.82 % | 99.5 % |

A non-digit counts as "stopped" if the CNN says "not a digit" or the gate asks a human. The full
ANFIS system stops 98.3 % of generated shapes, 99.9 % of letters and 99.6 % of "digit + strokes".
In v1, 72.9 % of non-digits got through.

**Be honest about the size of these differences: the three gates are tied.** Over our retraining
runs the winner changed every time (ANFIS, then the fixed threshold, then the MLP), always by less
than 0.002 in area, i.e. a handful of test images. With these 4 confidence-based features, a
learned gate cannot beat a well-chosen threshold by much, because top-1, margin and entropy carry
nearly the same information (see the experiment below). What the ANFIS adds is **readable,
calibrated rules**: you can see *why* it asks, and each rule's P(wrong) matches the real error
rate. Run with other seeds (`SEED` in `src/config.py`) to report a mean ± spread.

### Experiment: replacing "top-1 prob" with a "stability" input (did not help)

top-1 prob and margin are 0.99 correlated (entropy −0.97), so three of the four inputs measure
the same thing. We replaced top-1 with **stability**: how much the CNN's answer changes on 16
slightly rotated, shifted, resized and slanted copies of the image. That kept the ANFIS at
3⁴ = 81 rules (adding a 5th input would give 3⁵ = 243 rules, too many to learn from ~700 mistakes
or to read). Result (`results/experiment_stability_input.txt`): area 0.9888 instead of 0.9899,
and the drawing that motivated it was still accepted (P(wrong) 3.2 %, because "high margin +
medium stability" really has only a ~5.5 % error rate in the data). We went back to top-1 and fixed
the problem in the CNN instead (above). A negative result, but a measured one.

### The user's own 48 demo drawings

* Non-digits (T, Z, lines, hourglasses, crossed boxes, scribbles, the letter ب, four of the five
  "a inside a Λ"): v1 accepted most of them as 0, 5, 6 or 7 → now **"not a digit"** or
  **"ask a human"** for every one.
* Dots: now accepted as **۰** (99.9 %).
* The Persian-style ۴ (two drawings): v1 read it as ۲ and ۳ → v2 reads **۴**.
* ۱ ۳ ۴ ۵ ۶ ۷ ۸ are read correctly. Unclear shapes (an "O", some faint pencil drawings) go to
  **ask a human**.
* **Still wrong:** one "a inside a Λ" where the a touches the Λ is accepted as ۵ (92 %; the
  ANFIS gives 7.6 % risk, just under the 8.6 % limit). After preprocessing it really looks like a
  pointed loop, i.e. like ۵. We stopped tuning there on purpose: retraining until one particular
  drawing passes would fit the model to that single example. In the demo, the human-check
  buttons are the way to correct it.

### Top learned rules (from `results/gate_results.txt`)

* IF top-1 prob is HIGH AND margin is HIGH AND entropy is LOW AND ink is MEDIUM
  THEN P(wrong) = 0.01 → accept *(covers 22.9 % of samples; real CNN error rate there 0.9 %)*
* IF top-1 prob is HIGH AND margin is MEDIUM AND entropy is LOW AND ink is MEDIUM
  THEN P(wrong) = 0.02 → accept *(7.8 %; real 1.6 %)*
* IF top-1 prob is MEDIUM AND margin is LOW AND entropy is MEDIUM AND ink is MEDIUM
  THEN P(wrong) = 0.44 → ask a human *(1.1 %; real 44.1 %)*
* IF top-1 prob is MEDIUM AND margin is LOW AND entropy is MEDIUM AND ink is LOW
  THEN P(wrong) = 0.46 → ask a human *(0.6 %; real 45.5 %)*

The rule outputs match the real error rates closely, so the ANFIS is *calibrated*.

### Design decisions worth explaining in the presentation

1. **Split by base image**, not by image: otherwise augmented copies of test digits leak into training.
2. **Test on other writers (UHaT)**: a test set from the same few writers hid v1's problem (98 % vs. 55 %).
3. **Stroke normalisation** (thin to the centre line, then redraw with a fixed pen, with tiny side branches removed): pencil, pen and brush all look the same to the CNN.
4. **Transfer learning**: pre-train on 54,000 Persian digits, then fine-tune on Urdu data, mixing in some Persian digits so the model does not forget them.
5. **"Not a digit" class** instead of trusting confidence: the CNN was confidently wrong on non-digits.
   Later extended with "digit + extra strokes" after a demo drawing fooled it.
6. **Cross-fitting**: the gates need CNN predictions on images the CNN has never seen. 4 folds → 16,661 out-of-fold predictions, 756 mistakes to learn from. A "digit + strokes" image stays in the same fold as the digit it was made from.
7. **Minimum membership-function width (σ ≥ 0.15)**: without it, gradient descent shrank the Gaussians into narrow spikes with gaps between them.
8. **Same preprocessing in training and in the app** (`src/preprocess.py`).
9. **Cleaning only the training data**: images that become the exact ۰ dot but are labelled
   otherwise are removed from training, never from the test sets.

## Report outline

1. **Introduction**
   * Problem: reading handwritten Urdu numerals (forms, cheques, exam sheets).
   * A classifier that always answers is dangerous when it is unsure → *classification with a reject option* / human-in-the-loop.
   * Idea: a CNN reads the digit, an ANFIS decides whether to trust it. NN + fuzzy logic: the ANFIS is a fuzzy system whose parameters are learned like a neural network, and its rules stay readable.
   * Contributions: from-scratch ANFIS with hybrid learning; leakage-free evaluation on two Urdu test sets; comparison with a fixed threshold and an MLP gate; "not a digit" class; demo app.
2. **Dataset**
   * Kaggle Urdu digits (CC0), UHaT (Urdu digits + letters, 900+ writers), HODA (Persian, pre-training only), generated non-digits. Licences and citations.
   * Urdu vs. Persian vs. Arabic numerals: ۴ ۵ ۶ ۷ differ; why HODA is only used for pre-training and PMU-UD not at all.
   * Data leakage and how we avoided it: split by base image; a separate test set from other writers.
   * Preprocessing: invert, binarise, remove specks, crop, scale into a 40×40 box, **stroke normalisation**, dot for ۰, centre in 64×64 (one function for training and for the app).
3. **CNN**
   * Architecture (3 conv blocks + 2 fully connected layers, 11 outputs). Training: Adam, cosine learning rate, random affine augmentation, cross-entropy.
   * Transfer learning: pre-training on HODA + non-digits, then fine-tuning on Urdu.
   * Cross-fitting: why the gate needs predictions on digits the CNN has never seen.
   * Results: the v1 → v2 table (same writers vs. other writers); non-digits caught, including "digit + extra strokes" (65 % → 97 %).
4. **ANFIS theory**
   * Fuzzy sets, Gaussian membership functions, Sugeno (TSK) fuzzy inference.
   * The 5 layers: fuzzification → rule firing strength (product T-norm) → normalisation → first-order linear consequents → sum.
   * Hybrid learning rule: the output is linear in the consequent parameters (→ least squares); gradient descent for the premise parameters.
   * Our inputs: the 4 certainty features; target: CNN wrong (1) / right (0); output ≈ P(CNN wrong). Grid partition: 3 MFs × 4 inputs = 81 rules.
5. **Results**
   * Main graph: accuracy on accepted samples vs. % sent to a human: ANFIS vs. fixed threshold vs. MLP.
   * Table at 0 / 1 / 2 / 5 / 10 / 20 % rejection; operating points (threshold chosen on dev, reported on test); non-digits stopped.
   * Membership functions before/after training; training error curve.
   * Top learned rules in plain English; the rule outputs match the real error rates.
   * The "stability" experiment: why a 5th input would give 243 rules, why we swapped instead, and why it did not help.
   * Demo screenshots: a digit accepted, an unclear one sent to a human (e.g. CNN 88 % sure of ۵, so a fixed 0.8 threshold would accept it, but the ANFIS says P(wrong) = 27 % → ask a human), a letter rejected as "not a digit". v1 vs. v2 on our own drawings.
   * Human-in-the-loop: the human answers collected in the demo (`answers.csv`): how often ACCEPT was right, how often asking a human was needed, and accuracy on this real-world test set (`test_my_drawings.py`).
6. **Limitations and future work**
   * The ANFIS learns only from the CNN's confidence. It cannot catch a mistake the CNN makes *confidently*; that is why the "not a digit" class was needed.
   * "Not a digit" only knows the kinds of non-digits it was trained on (letters and our shapes). A new kind of drawing can still fool it.
   * Grid partition: rules grow as 3^n (81 rules for 4 inputs) → curse of dimensionality.
   * The 4 features are strongly correlated (top-1 / margin 0.99, top-1 / entropy −0.97). Replacing top-1 with a "stability" input did not help (see the experiment). After stroke normalisation, "ink" mostly measures stroke *length*.
   * The three gates are tied on the main graph; the winner changed between runs (always by < 0.002 area).
   * One drawing type (a ۵-like loop touching an extra Λ) can still be accepted as ۵; the "not a digit" class only knows the kinds of non-digits it was trained on.
   * Only one random seed; the differences between the gates are small.
   * CPU training takes ~45 min; the fine-tuning uses only a few epochs.
   * Future: a real-world test set from classmates (`test_my_drawings.py`), an ensemble of CNNs (their disagreement as a 5th feature), clustering-based ANFIS rules instead of a grid.

## Sources

* Kaggle Urdu Digits Dataset: https://www.kaggle.com/datasets/muhammadhammadev/urdu-digits-dataset
* UHaT: https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset
* HODA reader + data: https://github.com/amir-saniyan/HodaDatasetReader
* PMU-UD (checked, not used): https://archive.ics.uci.edu/ (PMU-UD dataset)
* Jang, J.-S. R., "ANFIS: Adaptive-Network-based Fuzzy Inference System", *IEEE Trans. SMC* 23(3), 1993
