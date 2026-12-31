"""Train, gate, and load through a real (local) MLflow registry."""

import mlflow
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from sentiment_analysis import registry
from sentiment_analysis.evaluation import Thresholds
from sentiment_analysis.pipeline import GateFailedError, TrainConfig, gate, train

NAME = "sentiment_test"
LENIENT = Thresholds(min_macro_f1=0.5, min_class_recall=0.5, min_behavioural_accuracy=0.0)
IMPOSSIBLE = Thresholds(min_macro_f1=1.1)


@pytest.fixture
def version(tracking, data_dir):
    return train(data_dir, NAME, "test", TrainConfig(min_df=1))


def test_train_gate_and_serve_contract(version, data_dir):
    client = registry.client_for(NAME)
    assert str(registry.resolve(client, NAME, None).version) == version
    assert registry.find_by_alias(client, NAME, registry.CHAMPION) is None

    metrics = gate(data_dir, NAME, LENIENT)
    tagged = client.get_model_version(NAME, version)
    assert tagged.tags[registry.GATE_TAG] == registry.GATE_PASSED
    logged = client.get_run(tagged.run_id).data.metrics
    assert logged["test_macro_f1"] == pytest.approx(metrics["macro_f1"])

    with pytest.raises(GateFailedError, match="macro_f1"):
        gate(data_dir, NAME, IMPOSSIBLE)
    tagged = client.get_model_version(NAME, version)
    assert tagged.tags[registry.GATE_TAG] == registry.GATE_FAILED

    model = mlflow.pyfunc.load_model(f"models:/{NAME}/{version}")
    result = model.predict(pd.DataFrame({"text": ["amazing food", "rude staff"]}))
    assert list(result.columns) == ["label", "p_negative", "p_neutral", "p_positive"]
    assert result["label"].tolist() == ["positive", "negative"]
    assert result.filter(like="p_").sum(axis=1).tolist() == pytest.approx([1, 1])

    with pytest.raises(MlflowException, match=r"blank at row\(s\) \[1\]"):
        model.predict(pd.DataFrame({"text": ["fine", "  "]}))


def test_missing_challenger_is_explained(tracking):
    client = registry.client_for(NAME)
    client.create_registered_model(NAME)
    with pytest.raises(LookupError, match="sentiment train"):
        registry.resolve(client, NAME, None)
