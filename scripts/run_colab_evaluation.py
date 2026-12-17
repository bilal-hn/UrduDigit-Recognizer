"""Evaluate a frozen UrduDigit-Recognizer training run on an existing Colab GPU session."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from run_colab_training import REMOTE_ROOT, ROOT, colab_exec, sync_source

ARTIFACTS = ("cnn.pt", "anfis.pt", "gate_config.json", "training_manifest.json")
REMOTE_ARCHIVE = f"{REMOTE_ROOT}/evaluation-checkpoints.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="An existing Colab GPU session name")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "training")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="urdu-evaluation-") as temp:
        path = Path(temp) / "evaluation-checkpoints.zip"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for name in ARTIFACTS:
                archive.write(args.run_dir / name, name)
        sync_source(args.session)
        subprocess.run(
            ["colab", "upload", "-s", args.session, str(path), REMOTE_ARCHIVE],
            cwd=ROOT,
            check=True,
        )

    colab_exec(args.session, "notebooks/02_evaluation.ipynb")
    report = ROOT / "runs" / "evaluation" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["colab", "download", "-s", args.session, f"{REMOTE_ROOT}/runs/evaluation/report.json", str(report)],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
