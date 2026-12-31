import pytest

from sentiment_analysis import cli


@pytest.fixture
def deployed(monkeypatch):
    calls = []
    monkeypatch.setattr("databricks.sdk.WorkspaceClient", lambda: "workspace")
    monkeypatch.setattr(cli, "deploy", lambda *args: calls.append(args))
    return calls


def test_job_parameters_reach_deploy(deployed):
    cli.main(["deploy", "--model-name=a.b.c", "--endpoint=e", "--scale-to-zero=false"])
    [(_, model, endpoint, version)] = deployed
    assert (model, version) == ("a.b.c", None)
    assert endpoint == cli.EndpointConfig("e", scale_to_zero=False)


def test_ambiguous_boolean_is_rejected(deployed):
    with pytest.raises(SystemExit):
        cli.main(["deploy", "--endpoint=e", "--scale-to-zero=no"])
    assert deployed == []
