"""Save one human label per reading in the shared drawing and CSV collection."""

from collections import OrderedDict
import csv
from datetime import datetime
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4

from filelock import FileLock

from config import ROOT
from data import NOT_A_DIGIT
from inference import DECISION_NAMES, LABELS, Reading


HUMAN_DIR = Path(os.environ.get("URDU_DIGIT_FEEDBACK_DIR", ROOT / "my_test_set"))
LOG_COLUMNS = ["time", "file", "system_decision", "cnn_guess", "p_wrong", "human_answer"]
FEEDBACK_UNAVAILABLE = "This reading has already been answered or expired. Read the image again to submit another label."


class FeedbackUnavailableError(LookupError):
    pass


class FeedbackStore:
    def __init__(self, directory=HUMAN_DIR, *, capacity=64, lifetime=1800):
        self.directory = directory
        self.log = directory / "answers.csv"
        self.log_lock = FileLock(directory / ".answers.lock")
        self.capacity = capacity
        self.lifetime = lifetime
        self.pending: OrderedDict[str, tuple[float, Reading]] = OrderedDict()
        self.lock = Lock()

    def _expire(self, now):
        while self.pending and next(iter(self.pending.values()))[0] <= now:
            self.pending.popitem(last=False)

    def add(self, reading):
        with self.lock:
            now = monotonic()
            self._expire(now)
            if len(self.pending) >= self.capacity:
                self.pending.popitem(last=False)
            reading_id = uuid4().hex
            self.pending[reading_id] = (now + self.lifetime, reading)
        return reading_id

    def save(self, reading_id, label):
        if type(label) is not int or not 0 <= label <= NOT_A_DIGIT:
            raise ValueError("The human label must be a class from 0 to 10.")

        with self.lock:
            self._expire(monotonic())
            entry = self.pending.get(reading_id)
            if entry is None:
                raise FeedbackUnavailableError(FEEDBACK_UNAVAILABLE)
            _, reading = entry
            self._append(reading, label)
            del self.pending[reading_id]

        correct = reading.cnn_guess == label
        if reading.decision == "review":
            note = ("The CNN's guess was right, so a human did not need to correct it."
                    if correct else "The CNN's guess was wrong, so asking a human was the right call.")
        elif reading.decision == "accept":
            note = ("The system accepted the digit, and you agree." if correct
                    else "The system accepted the wrong answer, so the gate missed this error.")
        else:
            note = ("The system said 'not a digit', and you agree." if correct
                    else "The system said 'not a digit', but it was a digit.")
        label_text = LABELS[label]["label"]
        if label != NOT_A_DIGIT:
            label_text = f"{label_text} ({label})"
        return {
            "label": label,
            "correct": correct,
            "message": f"Saved as {label_text}. {note}",
            "feedback": self.summary(),
        }

    def _append(self, reading, label):
        folder = self.directory / ("not_a_digit" if label == NOT_A_DIGIT else str(label))
        folder.mkdir(parents=True, exist_ok=True)
        with self.log_lock, TemporaryDirectory(dir=self.directory) as work:
            now = datetime.now()
            image_path = folder / (now.strftime("%Y%m%d_%H%M%S_%f") + ".png")
            if image_path.exists():
                image_path = image_path.with_stem(f"{image_path.stem}_{uuid4().hex}")
            pending_image = Path(work) / "drawing.png"
            reading.image.save(pending_image)
            pending_log = Path(work) / self.log.name
            if self.log.exists():
                copyfile(self.log, pending_log)
            with pending_log.open("a", newline="", encoding="utf-8") as log:
                writer = csv.writer(log)
                if log.tell() == 0:
                    writer.writerow(LOG_COLUMNS)
                writer.writerow([
                    now.isoformat(timespec="seconds"), f"{folder.name}/{image_path.name}",
                    DECISION_NAMES[reading.decision], reading.cnn_guess, f"{reading.p_wrong:.4f}", label,
                ])
            pending_image.replace(image_path)
            try:
                pending_log.replace(self.log)
            except OSError:
                image_path.unlink(missing_ok=True)
                raise

    def summary(self):
        decisions = {name: {"decision": code, "count": 0, "correct": 0} for code, name in DECISION_NAMES.items()}
        total = 0
        if not self.log.is_file():
            return {"total": total, "decisions": list(decisions.values())}
        with self.log_lock, self.log.open(newline="", encoding="utf-8") as log:
            for row in csv.DictReader(log):
                total += 1
                decision = decisions.get(row.get("system_decision"))
                if decision is not None:
                    decision["count"] += 1
                    decision["correct"] += int(row.get("cnn_guess") == row.get("human_answer"))
        return {"total": total, "decisions": list(decisions.values())}
