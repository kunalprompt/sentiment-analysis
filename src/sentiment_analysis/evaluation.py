"""Metrics, behavioural checks, and the promotion decision."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from sentiment_analysis.labels import LABELS, NEGATIVE, POSITIVE

Predictor = Callable[[pd.DataFrame], pd.DataFrame]

# Unambiguous sentences a reader would never dispute. Aggregate metrics can hide a
# regression on inputs like these, and star ratings contain label noise; these do not.
BEHAVIOURAL_CASES = (
    ("The food was amazing and the staff were lovely.", POSITIVE),
    ("Best service I have ever had, highly recommend!", POSITIVE),
    ("Absolutely perfect from start to finish.", POSITIVE),
    ("Delicious, friendly and great value.", POSITIVE),
    ("I love this place and will definitely be back.", POSITIVE),
    ("Terrible service and the food was cold.", NEGATIVE),
    ("Worst experience ever, never going back.", NEGATIVE),
    ("Rude staff, dirty tables, overpriced.", NEGATIVE),
    ("They lost my order and refused a refund.", NEGATIVE),
    ("Disgusting. I want my money back.", NEGATIVE),
    # Negation: hard for bag-of-words models, and common in real complaints.
    ("The food was not good.", NEGATIVE),
    ("I would not recommend this place.", NEGATIVE),
    ("Not worth the money.", NEGATIVE),
    ("I was not disappointed at all, it was great.", POSITIVE),
    ("You can't go wrong here.", POSITIVE),
)


@dataclass(frozen=True)
class Thresholds:
    min_macro_f1: float = 0.72
    min_class_recall: float = 0.50
    min_behavioural_accuracy: float = 0.80
    # Slack for sampling noise, so an equally good retrain is not rejected.
    max_macro_f1_drop: float = 0.005


def expected_calibration_error(
    probabilities: np.ndarray, correct: np.ndarray, bins: int = 10
) -> float:
    """Mean gap between confidence and accuracy, weighted by how many rows fall in each bin."""
    confidence = probabilities.max(axis=1)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    gap = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            gap += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(gap)


def evaluate(predict: Predictor, data: pd.DataFrame) -> dict[str, float]:
    predictions = predict(data[["text"]])
    y_true, y_pred = data["label"].to_numpy(), predictions["label"].to_numpy()
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)

    cases = pd.DataFrame(BEHAVIOURAL_CASES, columns=["text", "label"])
    behavioural = predict(cases[["text"]])["label"].to_numpy() == cases["label"].to_numpy()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        **{f"recall_{label}": float(recall) for label, recall in zip(LABELS, recalls, strict=True)},
        "calibration_error": expected_calibration_error(
            predictions[[f"p_{label}" for label in LABELS]].to_numpy(), y_true == y_pred
        ),
        "behavioural_accuracy": float(behavioural.mean()),
    }


def gate_failures(
    challenger: Mapping[str, float],
    champion: Mapping[str, float] | None,
    thresholds: Thresholds,
) -> list[str]:
    """Return every reason not to promote the challenger; empty means it passes."""
    minimums = {
        "macro_f1": thresholds.min_macro_f1,
        "behavioural_accuracy": thresholds.min_behavioural_accuracy,
        **{f"recall_{label}": thresholds.min_class_recall for label in LABELS},
    }
    # `not >=` rather than `<` so that a NaN metric fails the gate.
    failures = [
        f"{metric} {challenger[metric]:.4f} is below the minimum {minimum:.4f}"
        for metric, minimum in minimums.items()
        if not challenger[metric] >= minimum
    ]
    if champion is not None:
        floor = champion["macro_f1"] - thresholds.max_macro_f1_drop
        if not challenger["macro_f1"] >= floor:
            failures.append(
                f"macro_f1 {challenger['macro_f1']:.4f} regresses from the champion's "
                f"{champion['macro_f1']:.4f}"
            )
    return failures
