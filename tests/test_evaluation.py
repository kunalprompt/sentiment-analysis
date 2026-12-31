import numpy as np
import pandas as pd
import pytest

from sentiment_analysis.evaluation import (
    Thresholds,
    evaluate,
    expected_calibration_error,
    gate_failures,
)

GOOD = {
    "macro_f1": 0.80,
    "behavioural_accuracy": 1.0,
    "recall_negative": 0.8,
    "recall_neutral": 0.7,
    "recall_positive": 0.8,
}


def test_good_challenger_passes_without_a_champion():
    assert gate_failures(GOOD, None, Thresholds()) == []


@pytest.mark.parametrize("metric", GOOD)
@pytest.mark.parametrize("value", [0.1, float("nan")])
def test_each_minimum_is_enforced(metric, value):
    failures = gate_failures(GOOD | {metric: value}, None, Thresholds())
    assert [f.split()[0] for f in failures] == [metric]


@pytest.mark.parametrize(("champion_f1", "passes"), [(0.70, True), (0.804, True), (0.81, False)])
def test_regression_against_champion(champion_f1, passes):
    failures = gate_failures(GOOD, GOOD | {"macro_f1": champion_f1}, Thresholds())
    assert (not failures) == passes


def test_calibration_error():
    confident = np.array([[1.0, 0.0, 0.0]] * 4)
    assert expected_calibration_error(confident, np.array([True] * 4)) == 0
    assert expected_calibration_error(confident, np.array([True, False] * 2)) == 0.5


def test_ignoring_a_class_shows_in_its_recall():
    def always_positive(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"label": "positive", "p_negative": 0.0, "p_neutral": 0.0, "p_positive": 1.0},
            index=range(len(df)),
        )

    data = pd.DataFrame({"text": list("abc"), "label": ["positive", "positive", "neutral"]})
    metrics = evaluate(always_positive, data)
    assert metrics["recall_positive"] == 1
    assert metrics["recall_neutral"] == 0
    assert metrics["accuracy"] == pytest.approx(2 / 3)
