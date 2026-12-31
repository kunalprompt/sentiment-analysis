"""Model Registry conventions: aliases, tags, and lookups.

- `challenger`: the most recently trained version, not yet trusted.
- `champion`: the version that is live, set only after a healthy deployment.
- tag `gate=passed`: the version met the quality bar and may be deployed.
"""

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

CHAMPION, CHALLENGER = "champion", "challenger"
GATE_TAG, GATE_PASSED, GATE_FAILED = "gate", "passed", "failed"


def client_for(model_name: str) -> MlflowClient:
    """Use Unity Catalog for `catalog.schema.model` names, else the default registry."""
    if model_name.count(".") == 2:
        mlflow.set_registry_uri("databricks-uc")
    return MlflowClient()


def find_by_alias(client: MlflowClient, model_name: str, alias: str) -> ModelVersion | None:
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException as e:
        # A missing alias is RESOURCE_DOES_NOT_EXIST in Unity Catalog, but
        # INVALID_PARAMETER_VALUE in the open-source registry. Anything else
        # (permissions, network) must not be mistaken for "no champion yet".
        missing = e.error_code == "RESOURCE_DOES_NOT_EXIST" or (
            e.error_code == "INVALID_PARAMETER_VALUE" and "alias" in str(e).lower()
        )
        if missing:
            return None
        raise


def resolve(client: MlflowClient, model_name: str, version: str | None) -> ModelVersion:
    """Look up an explicit version, or the challenger when none is given."""
    if version is None:
        found = find_by_alias(client, model_name, CHALLENGER)
        if found is None:
            raise LookupError(f"{model_name} has no '{CHALLENGER}' version; run `sentiment train`")
        version = found.version
    # Fetch by number even after an alias lookup, so callers can rely on `tags`.
    return client.get_model_version(model_name, version)
