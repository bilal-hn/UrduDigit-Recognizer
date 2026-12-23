# Findings

- The app is Gradio Blocks in `src/app.py`.
- `analyse()` currently returns outputs in order: verdict, CNN probability label, details markdown, preprocessed image, state, human-box visibility, human heading, human message.
- Layout currently renders probabilities and preprocessed image before the human answer controls, which puts diagnostics ahead of the intended review action.
- `src/app.py` also owns the human answer flow and persists confirmed labels to `my_test_set/answers.csv`; preserve this behavior.
- The ZIP extraction has no Git metadata. Do not describe edits as a commit or branch change.
