# Findings

- `src/app.py` is the Gradio demo and currently owns checkpoint loading, prediction presentation and human feedback. The existing worktree moves the verdict and correction controls ahead of diagnostics. Carry that order into React.
- `src/features.py` defines top-1 probability, top-1/top-2 margin, normalized entropy and ink coverage. It clips scaled values to the 0–1 training domain.
- `src/anfis.py` defines three Gaussians per input in the saved configuration and 81 rules. Labels are assigned by ordering learned centers. Curves must use effective sigma after clamping. The ANFIS clips the sum of weighted raw rule outputs when reporting the final error estimate.
- `runs/training/` contains the matching checkpoint/config trio used by the current demo, plus CNN epoch metrics across pretraining, four development folds and final fitting, gate MSE, and a training manifest. Training phase accuracy, held-out development-fold accuracy and held-out evaluation accuracy need distinct labels.
- `runs/evaluation/report.json` contains per-dataset results, a 10×11 confusion matrix, review curves, a decision breakdown, non-digit outcomes by type and provenance fields. Verify provenance linkage before associating metrics with a different loaded run. Dataset accuracy may describe overlapping subsets, so avoid combining counts across rows.
- Per-input live firing values are available. Global rule-use frequencies would require an additional data pass and are outside the proposed first release.
- Keep the local paths configurable and the existing Gradio demo usable. Reuse the feedback log and save an answer once per analysis, including on repeated submissions. Avoid displaying a prior result when a newer input supersedes it.
- No retraining is planned for the existing checkpoint bundle. Optional history/evaluation may be missing from other bundles. Required prediction artifacts, optional metrics and mismatched evaluation need separate user-facing states.
