"""Local HTTP API for the React recognizer and dashboard."""

from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
from pickle import UnpicklingError
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from config import MODELS_DIR, ROOT
from data import NOT_A_DIGIT
from dashboard_artifacts import CnnHistory, EvaluationReport, GateHistory
from feedback import HUMAN_DIR, FeedbackStore, FeedbackUnavailableError
from inference import CHECKPOINTS, LABELS, BlankImageError, DigitRecognizer


EVALUATION_REPORT = Path(os.environ.get("URDU_DIGIT_EVALUATION_REPORT", ROOT / "runs" / "evaluation" / "report.json"))
WEB_DIST = ROOT / "web" / "dist"
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
LOGGER = logging.getLogger(__name__)


class FeedbackRequest(BaseModel):
    id: str
    label: Annotated[int, Field(strict=True, ge=0, le=NOT_A_DIGIT)]


def read_artifact(path, schema=None):
    try:
        data = path.read_bytes()
        artifact = json.loads(data)
        if not isinstance(artifact, dict):
            raise ValueError("Expected a JSON object.")
        if schema is not None:
            schema.model_validate(artifact)
        json.dumps(artifact, allow_nan=False)
        return artifact, sha256(data).hexdigest()
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError):
        LOGGER.warning("Could not read artifact %s", path, exc_info=True)
        return None, None


def evaluation_metadata(path, recognizer, manifest_hash):
    report, _ = read_artifact(path, EvaluationReport)
    if report is None:
        return {"status": "unverified" if path.exists() else "missing", "report": None}
    provenance = report.get("provenance")
    hashes = provenance.get("training_artifacts_sha256") if isinstance(provenance, dict) else None
    if recognizer is None or not isinstance(hashes, dict):
        return {"status": "unverified", "report": None}

    expected = {**recognizer.artifact_hashes, "training_manifest.json": manifest_hash}
    if any(hashes.get(name) and digest and hashes[name] != digest for name, digest in expected.items()):
        return {"status": "mismatched", "report": None}
    if any(not hashes.get(name) or not digest for name, digest in expected.items()):
        return {"status": "unverified", "report": None}
    if report.get("threshold") != recognizer.threshold:
        return {"status": "mismatched", "report": None}
    return {"status": "matched", "report": report}


def create_app(run_dir=MODELS_DIR, evaluation_path=EVALUATION_REPORT, feedback_dir=HUMAN_DIR, web_dist=WEB_DIST):
    app = FastAPI(title="Urdu Digit Reader API")
    store = FeedbackStore(feedback_dir)
    error = None
    recognizer = None
    missing = [name for name in CHECKPOINTS if not (run_dir / name).is_file()]
    if missing:
        error = "Missing model artifacts: " + ", ".join(missing) + "."
    else:
        try:
            recognizer = DigitRecognizer(run_dir)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError):
            LOGGER.exception("Could not load model artifacts from %s", run_dir)
            error = "The saved CNN and ANFIS could not be loaded. Check the model artifacts."

    manifest, manifest_hash = read_artifact(run_dir / "training_manifest.json")
    architecture = recognizer.describe() if recognizer else {"cnn": None, "anfis": None}
    model = {
        "ready": recognizer is not None,
        "error": error,
        "labels": LABELS,
        **architecture,
        "training": {
            "cnn": read_artifact(run_dir / "cnn_history.json", CnnHistory)[0],
            "gate": read_artifact(run_dir / "gate_history.json", GateHistory)[0],
            "manifest": manifest,
        },
        "evaluation": evaluation_metadata(evaluation_path, recognizer, manifest_hash),
    }

    @app.get("/api/model")
    def model_details():
        return {**model, "feedback": store.summary()}

    @app.post("/api/predict")
    def predict(image: Annotated[UploadFile, File()]):
        if recognizer is None:
            raise HTTPException(503, error)
        data = image.file.read(MAX_FILE_SIZE + 1)
        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(413, "Choose an image smaller than 10 MiB.")
        try:
            with Image.open(BytesIO(data)) as uploaded:
                if uploaded.width * uploaded.height > MAX_PIXELS:
                    raise HTTPException(413, "Choose an image with at most 16 million pixels.")
                decoded = ImageOps.exif_transpose(uploaded)
        except Image.DecompressionBombError as exc:
            raise HTTPException(413, "Choose an image with at most 16 million pixels.") from exc
        except (OSError, ValueError, SyntaxError) as exc:
            raise HTTPException(422, "Choose a valid image file.") from exc

        try:
            prediction = recognizer.predict(decoded)
        except BlankImageError as exc:
            raise HTTPException(422, str(exc)) from exc
        response = prediction.as_json()
        return {"id": store.add(prediction.reading), **response}

    @app.get("/api/feedback")
    def feedback_summary():
        return store.summary()

    @app.post("/api/feedback")
    def save_feedback(request: FeedbackRequest):
        try:
            return store.save(request.id, request.label)
        except FeedbackUnavailableError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OSError as exc:
            LOGGER.exception("Could not save human feedback")
            raise HTTPException(500, "The answer could not be saved. Try again.") from exc

    if (web_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="dashboard")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
