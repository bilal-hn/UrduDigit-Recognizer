"""Send this checkout to an existing Colab GPU session and run its notebook."""

import argparse
import base64
import io
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/content/UrduDigit-Recognizer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="An existing Colab GPU session name")
    args = parser.parse_args()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for path in sorted((ROOT / "src").glob("*.py")):
            bundle.add(path, arcname=f"src/{path.name}")
    encoded = base64.b64encode(archive.getvalue()).decode("ascii")
    source_loader = f"""\
import base64
import io
from pathlib import Path
import sys
import tarfile

root = Path({REMOTE_ROOT!r})
root.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({encoded!r}))) as archive:
    archive.extractall(root, filter="data")
for name, module in list(sys.modules.items()):
    if str(getattr(module, "__file__", "")).startswith(str(root / "src") + "/"):
        sys.modules.pop(name, None)
"""
    command = ["colab", "exec", "-s", args.session, "--timeout", "900", "-f"]
    with TemporaryDirectory(prefix="urdu-colab-") as temp:
        loader = Path(temp) / "load_source.py"
        loader.write_text(source_loader, encoding="utf-8")
        subprocess.run([*command, str(loader)], cwd=ROOT, check=True)
    subprocess.run([*command, "notebooks/01_training.ipynb"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
