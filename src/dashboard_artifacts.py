"""Validate the saved metrics consumed by the dashboard."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, NonNegativeInt, model_validator

from data import NOT_A_DIGIT


Fraction = Annotated[FiniteFloat, Field(ge=0, le=1)]
ConfusionRow = Annotated[list[NonNegativeInt], Field(min_length=NOT_A_DIGIT + 1, max_length=NOT_A_DIGIT + 1)]


class Artifact(BaseModel):
    model_config = ConfigDict(strict=True)


class Epoch(Artifact):
    epoch: NonNegativeInt
    loss: FiniteFloat
    accuracy: Fraction
    learning_rate: FiniteFloat
    elapsed_seconds: FiniteFloat


class TrainingPhase(Artifact):
    epochs: list[Epoch]
    held_out_accuracy: Fraction | None = None


class CnnHistory(Artifact):
    phases: dict[str, TrainingPhase]
    device_name: str | None = None


class GateHistory(Artifact):
    mse: list[FiniteFloat]
    out_of_fold_samples: NonNegativeInt
    out_of_fold_errors: NonNegativeInt


class DatasetMetrics(Artifact):
    n: NonNegativeInt
    cnn_correct: NonNegativeInt
    cnn_accuracy: Fraction | None


class DecisionCounts(Artifact):
    n: NonNegativeInt
    accepted: NonNegativeInt
    referred: NonNegativeInt
    cnn_non_digit: NonNegativeInt


class UrduGateMetrics(DecisionCounts):
    accepted_correct: NonNegativeInt
    accepted_accuracy: Fraction | None


class NonDigitMetrics(DecisionCounts):
    false_accept_rate: Fraction | None


class ReviewCurves(Artifact):
    review_rate: list[Fraction]
    coverage: list[Fraction]
    anfis_accuracy: list[Fraction]
    confidence_accuracy: list[Fraction]

    @model_validator(mode="after")
    def check_alignment(self):
        if not len(self.review_rate) == len(self.coverage) == len(self.anfis_accuracy) == len(self.confidence_accuracy):
            raise ValueError("Review curves must share the same budget points.")
        return self


class EvaluationReport(Artifact):
    threshold: Fraction
    datasets: dict[str, DatasetMetrics]
    urdu_gate: UrduGateMetrics
    non_digits: dict[str, NonDigitMetrics]
    confusion_matrix: Annotated[list[ConfusionRow], Field(min_length=NOT_A_DIGIT, max_length=NOT_A_DIGIT)]
    review_curves: ReviewCurves
