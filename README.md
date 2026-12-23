# UrduDigit-Recognizer

Recognize a single handwritten Urdu digit from a sketch or image. A PyTorch convolutional neural network classifies digits ۰–۹ and non-digits. An ANFIS gate flags uncertain predictions for a human check. Urdu Digit Studio pairs a React recognizer with CNN, ANFIS, and evaluation charts.

## Demo

![Urdu Digit Studio accepts a handwritten digit, sends an ambiguous sketch for human review, and displays the membership functions, fuzzy rules, and model performance.](docs/demo.gif)

[Watch the full walkthrough (MP4)](docs/demo.mp4?raw=true)

## Explore the data in Colab

Open [the data inspection notebook](notebooks/03_data_inspection.ipynb) to view Kaggle originals and stored variants, training-time augmentation, UHaT handwriting, HODA Persian digits, and generated non-digits. Save a copy in Google Drive to keep cell outputs and add your own experiments. Do not publish a copy containing UHaT sample outputs.

From the CLI, start a CPU Colab session and run the notebook. The CLI writes results to `03_data_inspection_output.ipynb`, which you can open in Euporie:

```bash
colab new -s urdu-data
python scripts/run_colab_data_inspection.py urdu-data
euporie notebook notebooks/03_data_inspection_output.ipynb
```

To add experiments, edit the source notebook with `euporie notebook notebooks/03_data_inspection.ipynb`, save it, and rerun the script. It executes the whole source notebook in order and refreshes the output copy. Running a cell directly in Euporie uses your local Python kernel instead. Stop the session when finished with `colab stop -s urdu-data`.

## Train in Colab

Run the [training notebook](notebooks/01_training.ipynb) with a Colab GPU. The [executed Tesla T4 notebook](notebooks/01_training_output.ipynb) shows the input images, split sizes, CNN losses and development-fold results, and the ANFIS training curve.

From an authenticated Colab CLI checkout, start a GPU runtime and send this project's source and notebook to it.

```bash
colab new -s urdu-digit --gpu T4
python scripts/run_colab_training.py urdu-digit
```

The CLI saves `notebooks/01_training_output.ipynb` in this checkout. The notebook writes model checkpoints, epoch histories, and a run manifest to `/content/UrduDigit-Recognizer/runs/training` in Colab. A new run starts from random CNN weights. Use an empty run directory for a fresh run, or set `RESUME = True` in the setup cell to resume from saved CNN phases on the same data and device.

To run in browser Colab, put an authenticated checkout at `/content/UrduDigit-Recognizer`, open `notebooks/01_training.ipynb`, and select a GPU runtime.

## Evaluate a completed run

The [evaluation notebook](notebooks/02_evaluation.ipynb) uses the saved CNN and ANFIS checkpoints and the training run's review cutoff. It reports held-out digit accuracy, a confusion matrix, and the breakdown of automatic predictions, direct rejections, and human referrals. See the [executed evaluation notebook](notebooks/02_evaluation_output.ipynb) for the results.

With the checkpoints and training manifest in `runs/training`, use a Colab GPU session to reproduce the run.

```bash
colab new -s urdu-digit-eval --gpu T4
python scripts/run_colab_evaluation.py urdu-digit-eval
```

The command saves the notebook output locally and downloads a machine-readable report to `runs/evaluation/report.json`.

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
