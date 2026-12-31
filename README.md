# sentiment-analysis

Classifies customer reviews as negative, neutral, or positive, and serves the model on
[Databricks Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/).
MLflow tracks each run, versions each model, and records which version is live.

**New to machine learning or Databricks?** Start with the [beginner's guide](docs/BEGINNERS_GUIDE.md).

The model is a deliberately simple one: TF-IDF with logistic regression. The focus is on what
surrounds it, so that a bad model does not reach the endpoint, and one that does is rolled back.

```
download ──▶ train ──────────▶ gate ───────────────▶ deploy
Yelp data,   register as       fixed minimums, and   update endpoint, smoke test,
checksummed  @challenger       no worse than         then mark as @champion
                               @champion             (or restore the old version)
```

## Results

Trained on 100,000 Yelp reviews; tested on the full 50,000-review held-out split.

| Metric | Value | Gate |
| --- | --- | --- |
| Macro-F1 | 0.754 | ≥ 0.72, and at most 0.005 below the champion |
| Accuracy | 0.786 | |
| Recall: negative / neutral / positive | 0.827 / 0.617 / 0.829 | each ≥ 0.50 |
| Behavioural cases | 14 of 15 | ≥ 80% |
| Expected calibration error | 0.040 | |

Neutral is the weak class. [MODEL_CARD.md](MODEL_CARD.md) covers this and other limitations.

Served locally with `mlflow models serve` on an M1 Pro, one request at a time, HTTP latency was
4.4 ms at the median and 6.6 ms at p95 for a single review. Expect different numbers from a
Databricks endpoint.

## Run it locally

Needs Python 3.12. No Databricks account required.

```bash
make install
make check    # lint, types, tests
make train    # downloads ~320 MB, then trains and gates in about a minute
make serve    # http://localhost:5001
```

```bash
curl localhost:5001/invocations -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"text": "The food was amazing."}]}'
```

```json
{"predictions": [{"label": "positive", "p_negative": 0.001, "p_neutral": 0.021, "p_positive": 0.978}]}
```

Blank or missing text returns HTTP 400.

## Deploy to Databricks

Needs a workspace with Unity Catalog, serverless jobs, and Model Serving; the
[Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install); and permission to
create a schema in an existing catalog. Serving and jobs are billed.

```bash
source .venv/bin/activate          # the bundle builds the wheel with this Python
databricks auth login --host https://<your-workspace>
databricks bundle deploy -t dev --var catalog=<catalog>
databricks bundle run pipeline -t dev --var catalog=<catalog>
```

The first rollout is the slowest, because Databricks builds a container for the model. Then:

```bash
sentiment predict --endpoint sentiment-dev-<user> "Not worth the money."
```

To roll back, redeploy any version that has passed the gate:

```bash
sentiment deploy --model-name <catalog>.<schema>.sentiment_analysis \
  --endpoint <endpoint> --version <n>
```

`databricks bundle destroy` covers only what the bundle created: the job, schema, volume, and
experiment. The pipeline creates the endpoint and the registered model, so delete those first,
starting with `databricks serving-endpoints delete <endpoint>`.

## Design decisions

**The pipeline owns the endpoint, not the bundle.** A bundle deploy resets an endpoint to the
version written in YAML, which would undo the pipeline's last promotion.

**The gate scores the registered artifact.** It loads the model from the registry, as the endpoint
will, rather than reusing the in-memory one from training. The champion is re-scored on the same rows.

**`@champion` moves last.** It is set only after the live endpoint answers a smoke test, so the
alias always names a version that worked in production.

**One set of versions everywhere.** Dependencies are pinned to Databricks serverless environment 6.
The model is trained, tested, and served with the same scikit-learn.

**The dataset's escaping is undone.** About half the reviews contain a literal `\n` in place of a
newline, which turns "great\nfood" into the token "nfood". Real requests never look like that.

## Layout

| Path | Purpose |
| --- | --- |
| [src/sentiment_analysis/pipeline.py](src/sentiment_analysis/pipeline.py) | Train and gate steps |
| [src/sentiment_analysis/model.py](src/sentiment_analysis/model.py) | Classifier and serving contract |
| [src/sentiment_analysis/evaluation.py](src/sentiment_analysis/evaluation.py) | Metrics, behavioural cases, gate rules |
| [src/sentiment_analysis/deploy.py](src/sentiment_analysis/deploy.py) | Rollout, smoke test, automatic restore |
| [databricks.yml](databricks.yml), [resources/](resources/) | Job, schema, volume, experiment |

## Not included

- **Drift monitoring.** `--var log_payloads=true` logs requests and responses to Unity Catalog when
  the endpoint is first created, but nothing analyses them yet. The logs contain raw user text.
- **Canary traffic.** A rollout moves all traffic at once, after the new version is ready.
- **A transformer baseline.** It would probably do better on neutral reviews and negation, at a
  higher serving cost. That comparison has not been run.
