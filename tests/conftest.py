import mlflow
import pandas as pd
import pytest

POSITIVE = ["amazing food", "lovely staff", "great place", "delicious and perfect", "best ever"]
NEUTRAL = ["average meal", "it was okay", "nothing special", "decent but plain", "middling"]
NEGATIVE = ["terrible food", "rude staff", "worst place", "cold and disgusting", "never again"]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """A miniature dataset in the upstream format (0-4 stars)."""
    path = tmp_path_factory.mktemp("data")
    rows = [(t, 4) for t in POSITIVE] + [(t, 2) for t in NEUTRAL] + [(t, 0) for t in NEGATIVE]
    df = pd.DataFrame(rows * 4, columns=["text", "label"])
    df.to_parquet(path / "train.parquet")
    df.to_parquet(path / "test.parquet")
    return path


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    """An isolated MLflow tracking server and registry."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    yield
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)
