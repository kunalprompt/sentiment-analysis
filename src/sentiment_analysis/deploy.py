"""Roll a gated model version out to a Databricks Model Serving endpoint."""

import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import (
    AiGatewayConfig,
    AiGatewayInferenceTableConfig,
    EndpointCoreConfigInput,
    ServedEntityInput,
    ServingEndpointDetailed,
)

from sentiment_analysis import registry
from sentiment_analysis.labels import LABELS, NEGATIVE, POSITIVE

logger = logging.getLogger(__name__)

# The first deployment of a version builds a container image, which can be slow.
ROLLOUT_TIMEOUT = timedelta(minutes=45)

SMOKE_CASES = (
    ("The food was amazing and the staff were lovely.", POSITIVE),
    ("Terrible service and the food was cold.", NEGATIVE),
)


class SmokeTestError(RuntimeError):
    """The endpoint is up but does not answer correctly."""


@dataclass(frozen=True)
class EndpointConfig:
    name: str
    workload_size: str = "Small"
    scale_to_zero: bool = True
    log_payloads: bool = False


def query(workspace: WorkspaceClient, endpoint: str, texts: list[str]) -> list[dict[str, Any]]:
    response = workspace.serving_endpoints.query(
        endpoint, dataframe_records=[{"text": text} for text in texts]
    )
    return list(response.predictions or [])


def smoke_test(workspace: WorkspaceClient, endpoint: str) -> None:
    predictions = query(workspace, endpoint, [text for text, _ in SMOKE_CASES])
    if len(predictions) != len(SMOKE_CASES):
        raise SmokeTestError(f"Expected {len(SMOKE_CASES)} predictions, got {predictions!r}")
    for (text, expected), prediction in zip(SMOKE_CASES, predictions, strict=True):
        if prediction.get("label") != expected:
            raise SmokeTestError(f"Expected {expected!r} for {text!r}, got {prediction!r}")
        total = sum(prediction[f"p_{label}"] for label in LABELS)
        if abs(total - 1) > 1e-3:
            raise SmokeTestError(f"Probabilities sum to {total}, not 1: {prediction!r}")


def _get_endpoint(workspace: WorkspaceClient, name: str) -> ServingEndpointDetailed | None:
    try:
        return workspace.serving_endpoints.get(name)
    except NotFound:
        return None


def _live_version(endpoint: ServingEndpointDetailed | None, model_name: str) -> str | None:
    if endpoint is None or endpoint.config is None:
        return None
    for entity in endpoint.config.served_entities or []:
        if entity.entity_name == model_name:
            return entity.entity_version
    return None


def deploy(
    workspace: WorkspaceClient,
    model_name: str,
    config: EndpointConfig,
    version: str | None = None,
) -> str:
    """Serve `version` (default: the challenger), then make it champion. Returns the version.

    Databricks keeps the old version serving until the new one is ready, so a build
    or load failure never takes the endpoint down. A version that loads but answers
    wrongly is caught by the smoke test, and the previous version is restored.
    """
    client = registry.client_for(model_name)
    target = registry.resolve(client, model_name, version)
    if target.tags.get(registry.GATE_TAG) != registry.GATE_PASSED:
        raise PermissionError(
            f"{model_name} version {target.version} has not passed the gate; run `sentiment gate`"
        )

    # The open-source registry returns versions as int, Unity Catalog as str.
    new_version = str(target.version)

    def entities(v: str) -> list[ServedEntityInput]:
        return [
            ServedEntityInput(
                entity_name=model_name,
                entity_version=v,
                workload_size=config.workload_size,
                scale_to_zero_enabled=config.scale_to_zero,
            )
        ]

    endpoint = _get_endpoint(workspace, config.name)
    previous = _live_version(endpoint, model_name)
    logger.info("Rolling %s from version %s to %s", config.name, previous, new_version)
    if endpoint is None:
        workspace.serving_endpoints.create_and_wait(
            config.name,
            config=EndpointCoreConfigInput(name=config.name, served_entities=entities(new_version)),
            ai_gateway=_payload_logging(model_name) if config.log_payloads else None,
            timeout=ROLLOUT_TIMEOUT,
        )
    else:
        workspace.serving_endpoints.update_config_and_wait(
            config.name, served_entities=entities(new_version), timeout=ROLLOUT_TIMEOUT
        )

    try:
        smoke_test(workspace, config.name)
    except Exception:
        if previous is not None and previous != new_version:
            logger.exception("Smoke test failed; restoring version %s", previous)
            workspace.serving_endpoints.update_config_and_wait(
                config.name, served_entities=entities(previous), timeout=ROLLOUT_TIMEOUT
            )
        raise

    client.set_registered_model_alias(model_name, registry.CHAMPION, new_version)
    logger.info("Version %s is live and is now the champion", new_version)
    return new_version


def _payload_logging(model_name: str) -> AiGatewayConfig:
    """Log requests and responses to a Delta table beside the model."""
    catalog, schema, table = model_name.split(".")
    return AiGatewayConfig(
        inference_table_config=AiGatewayInferenceTableConfig(
            enabled=True, catalog_name=catalog, schema_name=schema, table_name_prefix=table
        )
    )


def score_locally(model_name: str, version: str | None, texts: list[str]) -> list[dict[str, Any]]:
    """Score with a registered version in this process, without an endpoint."""
    import mlflow

    target = registry.resolve(registry.client_for(model_name), model_name, version)
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{target.version}")
    result: pd.DataFrame = model.predict(pd.DataFrame({"text": texts}))
    return [{str(k): v for k, v in row.items()} for row in result.to_dict(orient="records")]
