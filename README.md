# UrduDigit-Recognizer

Recognize a single handwritten Urdu digit from a sketch or image. A PyTorch convolutional neural network classifies digits ۰–۹ and non-digits. An ANFIS gate flags uncertain predictions for a human check. The interactive demo uses Gradio.

## Train in Colab

Run the [training notebook](notebooks/01_training.ipynb) with a Colab GPU. The [executed Tesla T4 notebook](notebooks/01_training_output.ipynb) shows the input images, split sizes, CNN losses and development-fold results, and the ANFIS training curve.

From an authenticated Colab CLI checkout, start a GPU runtime and send this project's source and notebook to it.

```bash
colab new -s urdu-digit --gpu T4
python scripts/run_colab_training.py urdu-digit
```

The CLI saves `notebooks/01_training_output.ipynb` in this checkout. The notebook writes model checkpoints, epoch histories, and a run manifest to `/content/UrduDigit-Recognizer/runs/training` in Colab. A new run starts from random CNN weights. Use an empty run directory for a fresh run, or set `RESUME = True` in the setup cell to resume from saved CNN phases on the same data and device.

To run in browser Colab, put an authenticated checkout at `/content/UrduDigit-Recognizer`, open `notebooks/01_training.ipynb`, and select a GPU runtime.

## Run the demo

Put `cnn.pt`, `anfis.pt`, and `gate_config.json` from the same training run in `runs/training`.

```bash
python -m pip install -r requirements.txt
python src/app.py
```

The demo displays the preprocessed image, class scores, and fuzzy rules. Human corrections are saved locally in `my_test_set/`.

## Data and attribution

- [Urdu Digits Dataset by Muhammad Hammad](https://www.kaggle.com/datasets/muhammadhammadev/urdu-digits-dataset) supplies Urdu digit examples. Augmented copies stay with their originals in the data split.
- [UHaT by Hazrat Ali and collaborators](https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset) supplies Urdu digits and selected letters for research and educational use.
- [HODA by Khosravi and Kabir](https://github.com/amir-saniyan/HodaDatasetReader) supplies Persian digits 1–9 for pretraining and fine-tuning.
- Synthetic non-digits include shapes, scribbles, crossings, and two-digit drawings.

The repository builds on our group’s [Urdu Handwritten Digit Reader](https://github.com/ammarthedesigner309-hub/urdu-handwritten-digit-reader). The original commit and attribution are preserved in Git history.
