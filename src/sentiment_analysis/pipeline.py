"""Training and gating steps, each runnable as a separate job task."""

import logging
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import version as installed_version
from pathlib import Path

import mlflow
import pandas as pd

import sentiment_analysis
from sentiment_analysis import registry
from sentiment_analysis.data import REVISION, load_split
from sentiment_analysis.evaluation import Thresholds, evaluate, gate_failures
from sentiment_analysis.model import SIGNATURE, build_pipeline, save_pipeline

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(sentiment_analysis.__file__).parent

# Only what the endpoint needs to load and run the model.
SERVING_PACKAGES = ("mlflow", "numpy", "pandas", "scikit-learn")


class GateFailedError(RuntimeError):
    """The challenger did not meet the quality bar."""


@dataclass(frozen=True)
class TrainConfig:
    train_rows: int = 100_000
    C: float = 1.0
    max_features: int = 200_000
    min_df: int = 5
    seed: int = 42


def _serving_requirements() -> list[str]:
    return [f"{package}=={installed_version(package)}" for package in SERVING_PACKAGES]


def train(data_dir: Path, model_name: str, experiment: str, config: TrainConfig) -> str:
    """Fit, log, and register a model as the challenger. Returns its version."""
    client = registry.client_for(model_name)
    mlflow.set_experiment(experiment)
    data = load_split(data_dir, "train", config.train_rows, config.seed)

    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({**asdict(config), "dataset_revision": REVISION})
        logger.info("Training on %d reviews", len(data))
        pipeline = build_pipeline(config.C, config.max_features, config.min_df)
        pipeline.fit(data["text"], data["label"])
        mlflow.log_metric("vocabulary_size", len(pipeline["tfidf"].vocabulary_))

        artifact = Path(tmp) / "pipeline.joblib"
        save_pipeline(pipeline, artifact)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(PACKAGE_DIR / "serving_entrypoint.py"),
            artifacts={"pipeline": str(artifact)},
            # Ship this package's source in the model, so the endpoint does not
            # need access to a private package index.
            code_paths=[str(PACKAGE_DIR)],
            pip_requirements=_serving_requirements(),
            signature=SIGNATURE,
            input_example=pd.DataFrame({"text": ["Great food, slow service."]}),
            registered_model_name=model_name,
        )
    version = str(info.registered_model_version)
    client.set_registered_model_alias(model_name, registry.CHALLENGER, version)
    logger.info("Registered %s version %s (run %s)", model_name, version, run.info.run_id)
    return version


def gate(
    data_dir: Path,
    model_name: str,
    thresholds: Thresholds,
    version: str | None = None,
    test_rows: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a version against fixed minimums and the champion, and tag the outcome.

    Both are scored on the same held-out rows, through the registered artifact that
    would be deployed rather than the in-memory pipeline that produced it.
    """
    client = registry.client_for(model_name)
    candidate = registry.resolve(client, model_name, version)
    champion = registry.find_by_alias(client, model_name, registry.CHAMPION)
    data = load_split(data_dir, "test", test_rows, seed)

    def score(v: str | int) -> dict[str, float]:
        return evaluate(mlflow.pyfunc.load_model(f"models:/{model_name}/{v}").predict, data)

    metrics = score(candidate.version)
    champion_metrics = (
        score(champion.version)
        if champion is not None and champion.version != candidate.version
        else None
    )
    if candidate.run_id is None:
        raise ValueError(f"Version {candidate.version} has no training run to log metrics to")
    for name, value in metrics.items():
        client.log_metric(candidate.run_id, f"test_{name}", value)
        logger.info("%s = %.4f", name, value)

    failures = gate_failures(metrics, champion_metrics, thresholds)
    outcome = registry.GATE_FAILED if failures else registry.GATE_PASSED
    client.set_model_version_tag(model_name, candidate.version, registry.GATE_TAG, outcome)
    if failures:
        raise GateFailedError(f"Version {candidate.version} rejected: " + "; ".join(failures))
    logger.info("Version %s passed the gate", candidate.version)
    return metrics
