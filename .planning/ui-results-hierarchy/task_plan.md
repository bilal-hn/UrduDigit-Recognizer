# Task plan: improve the demo UI and add a data explorer notebook

- Goal: Make the demo decision and prediction easy to scan, and add a Colab notebook for inspecting every training image source.
- Scope: `src/app.py`, `notebooks/03_data_inspection.ipynb`, and README discovery link. Keep model behavior and training data intact.
- Worktree: `/home/bihhlal/Projects/Uni/UrduDigit-Recognizer`; starting revision `c1ca9ef` (`Evaluate frozen digit recognizer on held-out data`).
- Run mode: continuous.
- Overall state: complete.
- Acceptance criteria:
  - [x] Decision and prediction are visible together before diagnostic outputs.
  - [x] Main page follows a single-column flow instead of two side-by-side columns.
  - [x] Answer buttons follow the decision and prediction; CNN probabilities and ANFIS details are below.
  - [x] User-facing text is simpler and contains no emoji.
  - [x] Diff inspection confirms only UI order/copy changed; inference and answer logging stay intact.
  - [x] Data notebook covers Kaggle originals/variants, online augmentation, UHaT digits/letters, HODA, synthetic negatives, and digit composites.
  - [x] Notebook avoids relying on a pre-existing processed cache and documents Colab output persistence and UHaT sharing limits.
  - [x] README links to the data notebook and documents a Colab CLI to Euporie workflow.
  - [x] CLI helper runs the data notebook in an existing Colab session after syncing this checkout’s source.
- Current phase: complete.
- Next action: none.
