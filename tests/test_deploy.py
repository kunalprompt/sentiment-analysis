"""Rollout logic against a fake workspace and a fake registry."""

from types import SimpleNamespace

import pytest
from databricks.sdk.errors import NotFound

from sentiment_analysis import registry
from sentiment_analysis.deploy import EndpointConfig, SmokeTestError, deploy

MODEL = "main.sentiment.sentiment_analysis"
CONFIG = EndpointConfig("sentiment", scale_to_zero=False)


class FakeEndpoints:
    """Serves whichever version was configured last; versions in `broken` answer wrongly."""

    def __init__(self, live=None, broken=()):
        self.live, self.broken = live, broken
        self.rollouts, self.ai_gateway = [], None

    def _roll(self, entity):
        self.live = entity.entity_version
        self.rollouts.append(entity.entity_version)

    def get(self, name):
        if self.live is None:
            raise NotFound(name)
        entity = SimpleNamespace(entity_name=MODEL, entity_version=self.live)
        return SimpleNamespace(config=SimpleNamespace(served_entities=[entity]))

    def create_and_wait(self, name, *, config, ai_gateway, timeout):
        self.ai_gateway = ai_gateway
        self._roll(config.served_entities[0])

    def update_config_and_wait(self, name, *, served_entities, timeout):
        self._roll(served_entities[0])

    def query(self, name, *, dataframe_records):
        def predict(text):
            positive = ("amazing" in text) != (self.live in self.broken)
            return {
                "label": "positive" if positive else "negative",
                "p_negative": 0.1 if positive else 0.9,
                "p_neutral": 0.0,
                "p_positive": 0.9 if positive else 0.1,
            }

        return SimpleNamespace(predictions=[predict(r["text"]) for r in dataframe_records])


class FakeRegistry:
    def __init__(self, gate="passed"):
        self.gate, self.aliases = gate, {"challenger": "2"}

    def get_model_version(self, name, version):
        return SimpleNamespace(version=version, tags={"gate": self.gate})

    def get_model_version_by_alias(self, name, alias):
        return self.get_model_version(name, self.aliases[alias])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version


@pytest.fixture
def run(monkeypatch):
    def _run(endpoints, fake_registry, config=CONFIG, version=None):
        monkeypatch.setattr(registry, "client_for", lambda _: fake_registry)
        return deploy(SimpleNamespace(serving_endpoints=endpoints), MODEL, config, version)

    return _run


def test_first_deployment_creates_endpoint_with_payload_logging(run):
    endpoints, reg = FakeEndpoints(), FakeRegistry()
    assert run(endpoints, reg, EndpointConfig("sentiment", log_payloads=True)) == "2"
    assert reg.aliases["champion"] == "2"
    table = endpoints.ai_gateway.inference_table_config
    assert (table.catalog_name, table.schema_name) == ("main", "sentiment")


def test_update_promotes_challenger(run):
    endpoints, reg = FakeEndpoints(live="1"), FakeRegistry()
    run(endpoints, reg)
    assert endpoints.rollouts == ["2"]
    assert reg.aliases["champion"] == "2"


def test_explicit_version_allows_manual_rollback(run):
    endpoints, reg = FakeEndpoints(live="2"), FakeRegistry()
    run(endpoints, reg, version="1")
    assert endpoints.live == reg.aliases["champion"] == "1"


def test_failed_smoke_test_restores_previous_version(run):
    endpoints, reg = FakeEndpoints(live="1", broken={"2"}), FakeRegistry()
    with pytest.raises(SmokeTestError):
        run(endpoints, reg)
    assert endpoints.rollouts == ["2", "1"]
    assert "champion" not in reg.aliases


@pytest.mark.parametrize("gate", ["failed", None])
def test_ungated_version_never_reaches_the_endpoint(run, gate):
    endpoints = FakeEndpoints(live="1")
    with pytest.raises(PermissionError, match="has not passed the gate"):
        run(endpoints, FakeRegistry(gate))
    assert endpoints.rollouts == []
