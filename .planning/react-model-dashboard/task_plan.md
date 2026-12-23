# React recognizer and model dashboard

- Goal — Build a presentation-ready React app for recognizing a handwritten Urdu digit and explaining the CNN and ANFIS decisions from the saved training run.
- Worktree — `/home/bihhlal/Projects/Uni/UrduDigit-Recognizer`, branch `main`, starting revision `c1ca9ef`. Existing local README, Gradio, planning and data-inspection work predates this initiative.
- Run mode — Continuous. Implementation authorized.
- Overall state — Complete.
- Architecture — React with TypeScript and Vite, a small Python JSON API, and shared inference and feedback logic for React and Gradio. Local demo launch is in scope.
- Current phase — All implementation phases verified.
- Next action — None. Local launch and artifact paths are documented in README.md.

| Phase | Depends on | Planned GPT assignment | Acceptance criteria and verification |
| --- | --- | --- | --- |
| 1. Inference and data contract | Planning | GPT-6.3 Astra (high) for architecture and integration. GPT-6.2 Sol (medium) for API implementation. | [x] Draw/upload input reuses preprocessing and PyTorch checkpoints. Return all 11 scores, processed image, risk and cutoff, feature values, membership values and rule details. Preserve the Gradio entry point and existing human-label CSV format. Check result parity for accept, review and reject, including threshold equality and non-digit precedence. Check blank input, invalid images and repeat review submissions. |
| 2. Recognizer experience | Phase 1 contract | GPT-6.2 Sol (high) for React implementation. | [x] Responsive draw/upload flow with undo and clear, verdict and Urdu numeral, review or correction, and a local feedback summary. Show the result and review controls before diagnostics. Use restrained transitions and reduced-motion support. Verify mouse, touch and keyboard journeys, image replacement, errors and save confirmation. |
| 3. Membership and rules explorer | Phase 1 contract and Phase 2 navigation | GPT-6.2 Sol (high) for chart and rule implementation. | [x] Show top-1 probability, margin, entropy and ink coverage, with low/medium/high learned Gaussian curves for each input. Provide a combined comparison per feature and individual curve views for all 12. Show raw/scaled values, the current input marker, memberships, learned centers and effective widths. Show strongest rules first and allow inspecting all 81, with normalized firing strength, raw rule output and weighted contribution. Verify curve points against Python and that contributions reconstruct the unclipped gate score. |
| 4. CNN and evaluation dashboard | Phase 1 artifact contract and Phase 2 navigation | GPT-6.2 Sol (high) for dashboard implementation. | [x] Show CNN architecture and parameter count, per-sample class scores, epoch loss/accuracy by training phase, fold accuracy, ANFIS MSE, held-out accuracy by dataset, confusion matrix, decision breakdown, non-digit false accepts and review/coverage tradeoffs. Verify dimensions, labels and totals against JSON. Clearly identify missing metrics or evaluation that cannot be matched to the loaded run. |
| 5. Integration and demo verification | Phases 1–4 | GPT-6.3 Astra (xhigh) for independent review, GPT-6.3 Astra (high) for browser QA and integration. | [x] Run the production frontend build and backend smoke checks against the saved artifacts. Run Playwright for draw/upload, accept/review/reject, corrections, each chart area, and missing artifacts across desktop and mobile. Check reduced motion, keyboard focus, console errors and clean startup. Document a local launch and artifact locations. |

Model assignments are planned for implementation. Where a specified model is unavailable, use the closest available equivalent and record that choice.
