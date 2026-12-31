"""The classifier, and the MLflow wrapper that defines the serving contract.

Everything here is imported by the serving container, so keep imports light.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE
from mlflow.pyfunc.model import PythonModel
from mlflow.types import ColSpec, Schema
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentiment_analysis.labels import LABELS

SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("string", "text")]),
    outputs=Schema(
        [ColSpec("string", "label"), *(ColSpec("double", f"p_{label}") for label in LABELS)]
    ),
)


def build_pipeline(C: float, max_features: int, min_df: int) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),  # bigrams give a linear model some grip on negation
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=np.float32,
                ),
            ),
            # Neutral is half the size of the other classes. Without balancing, the
            # model buys accuracy by almost never predicting it.
            ("classifier", LogisticRegression(C=C, class_weight="balanced", max_iter=300)),
        ]
    )


class SentimentModel(PythonModel):
    """Takes a `text` column; returns the label and one probability per class."""

    def load_context(self, context: Any) -> None:
        self.pipeline: Pipeline = joblib.load(context.artifacts["pipeline"])

    # No type hints on model_input: MLflow would infer a second, conflicting signature.
    def predict(self, context, model_input, params=None):  # type: ignore[no-untyped-def]
        text: pd.Series = model_input["text"]
        blank = text.isna() | (text.fillna("").str.strip() == "")
        if blank.any():
            # A blank row would otherwise score as the class prior, which looks like
            # a real prediction. Fail loudly (HTTP 400) instead.
            rows = np.flatnonzero(blank)[:10].tolist()
            raise MlflowException(
                f"`text` must be non-empty; blank at row(s) {rows}",
                error_code=INVALID_PARAMETER_VALUE,
            )
        probabilities = self.pipeline.predict_proba(text)
        classes = self.pipeline.classes_
        result = pd.DataFrame({"label": classes[probabilities.argmax(axis=1)]})
        for i, label in enumerate(classes):
            result[f"p_{label}"] = probabilities[:, i].astype(float)
        return result


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    joblib.dump(pipeline, path, compress=3)
