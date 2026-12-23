# UrduDigit-Recognizer

Recognize a single handwritten Urdu digit from a sketch or image. A PyTorch convolutional neural network classifies digits ۰–۹ and non-digits. An ANFIS gate flags uncertain predictions for a human check. Urdu Digit Studio pairs a React recognizer with CNN, ANFIS, and evaluation charts.

## Demo

![Urdu Digit Studio accepts a handwritten digit, sends an ambiguous sketch for human review, and displays the membership functions, fuzzy rules, and model performance.](docs/demo.gif)

[Watch the full walkthrough (MP4)](docs/demo.mp4?raw=true)

## Run the notebooks

Open a notebook in your browser and choose a runtime for the task.

| Notebook | Open in Colab | Runtime |
| --- | --- | --- |
| [Explore the data](notebooks/03_data_inspection.ipynb) | [Data inspection](https://colab.research.google.com/github/bilal-hn/UrduDigit-Recognizer/blob/main/notebooks/03_data_inspection.ipynb) | CPU |
| [Train the CNN and ANFIS gate](notebooks/01_training.ipynb) | [Training](https://colab.research.google.com/github/bilal-hn/UrduDigit-Recognizer/blob/main/notebooks/01_training.ipynb) | GPU |
| [Evaluate a trained run](notebooks/02_evaluation.ipynb) | [Evaluation](https://colab.research.google.com/github/bilal-hn/UrduDigit-Recognizer/blob/main/notebooks/02_evaluation.ipynb) | GPU |

For training or evaluation, select a GPU under **Runtime → Change runtime type**. The notebooks import the project’s Python code. On a fresh Colab runtime, run this in a new code cell above the notebook’s setup cell to make the source available.

```python
!git clone https://github.com/bilal-hn/UrduDigit-Recognizer.git /content/UrduDigit-Recognizer
```

Then run the notebook cells in order. Save a copy in Google Drive if you want to keep edits or cell outputs. Download any checkpoints or reports you want to keep before the runtime resets.

### Explore the data

The notebook shows Kaggle originals and stored variants, training-time augmentation, UHaT handwriting, HODA Persian digits, and generated non-digits. Keep notebook outputs that contain UHaT sample images private.

### Train a model

The [executed Tesla T4 notebook](notebooks/01_training_output.ipynb) shows the input images, split sizes, CNN losses and development-fold results, and the ANFIS training curve. The training notebook saves checkpoints, epoch histories, and a run manifest in `/content/UrduDigit-Recognizer/runs/training` on Colab. Use an empty run directory for a fresh start, or set `RESUME = True` in the setup cell to resume from saved CNN phases on the same data and device.

### Evaluate a completed run

Place `cnn.pt`, `anfis.pt`, `gate_config.json`, and `training_manifest.json` from the same run in `/content/UrduDigit-Recognizer/runs/training` before running the evaluation notebook. If training ran in the same Colab runtime, the files are already there. Evaluation saves its report to `runs/evaluation/report.json` in the project folder. See the [executed evaluation notebook](notebooks/02_evaluation_output.ipynb) for held-out accuracy, the confusion matrix, and the breakdown of automatic predictions, direct rejections, and human referrals.

<details>
<summary>Optional Colab CLI workflow</summary>

From an authenticated local checkout with the Colab CLI configured, run the pair of commands for the notebook you want. For evaluation, place the four training artifacts listed above in the local `runs/training` folder first.

```bash
colab new -s urdu-data
python scripts/run_colab_data_inspection.py urdu-data

colab new -s urdu-digit --gpu T4
python scripts/run_colab_training.py urdu-digit

colab new -s urdu-digit-eval --gpu T4
python scripts/run_colab_evaluation.py urdu-digit-eval
```

The scripts save executed notebooks in `notebooks/` and download the evaluation report to `runs/evaluation/report.json`. Open the `.ipynb` output in any notebook viewer, such as JupyterLab, VS Code, or Euporie. Stop the CLI session when finished with `colab stop -s <session-name>`.

</details>

## Run Urdu Digit Studio

Put `cnn.pt`, `anfis.pt`, and `gate_config.json` from the same training run in `runs/training`.

```bash
python -m pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
python src/api.py
```

Open [Urdu Digit Studio](http://127.0.0.1:8000/) in your browser. Building the dashboard requires Node.js 20.19+ or 22.12+. For frontend development, run `npm --prefix web run dev` alongside the API and open the Vite URL shown in the terminal.

The demo shows the processed image and all 11 CNN class scores. In Model Explorer, select individual membership functions or overlay them for each of the four ANFIS inputs. After a prediction, inspect all 81 rules and their weighted contributions. The performance view displays training curves and held-out evaluation metrics when the run artifacts are available.

- Put `cnn_history.json`, `gate_history.json`, and `training_manifest.json` next to the checkpoints to show the saved training run details.
- Put `report.json` in `runs/evaluation`. The performance view verifies that the report belongs to the loaded run before showing its metrics.
- Set `URDU_DIGIT_RUN_DIR`, `URDU_DIGIT_EVALUATION_REPORT`, or `URDU_DIGIT_FEEDBACK_DIR` to use different paths. By default, human labels and images are saved locally in `my_test_set/`.

The Gradio demo is also available with `python src/app.py` or `run_demo.bat` on Windows. It uses the same prediction and feedback logic.

## Data and attribution

- [Urdu Digits Dataset by Muhammad Hammad](https://www.kaggle.com/datasets/muhammadhammadev/urdu-digits-dataset) supplies Urdu digit examples. Augmented copies stay with their originals in the data split.
- [UHaT by Hazrat Ali and collaborators](https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset) supplies Urdu digits and selected letters for research and educational use.
- [HODA by Khosravi and Kabir](https://github.com/amir-saniyan/HodaDatasetReader) supplies Persian digits 1–9 for pretraining and fine-tuning.
- Synthetic non-digits include shapes, scribbles, crossings, and two-digit drawings.

The repository builds on our group’s [Urdu Handwritten Digit Reader](https://github.com/ammarthedesigner309-hub/urdu-handwritten-digit-reader). The original commit and attribution are preserved in Git history.
