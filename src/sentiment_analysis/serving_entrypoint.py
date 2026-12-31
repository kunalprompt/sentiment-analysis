"""Executed by MLflow to construct the model ("models from code").

Logging this file, rather than a pickled object, keeps the wrapper reviewable and
independent of cloudpickle.
"""

from mlflow.models import set_model

from sentiment_analysis.model import SentimentModel

set_model(SentimentModel())
