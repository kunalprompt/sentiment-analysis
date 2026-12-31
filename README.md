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
make check
make train
make serve
```

`make check` runs the linter, type checker, and tests. `make train` downloads about 320 MB, then
trains and gates in about a minute. `make serve` listens on http://localhost:5001; from another
terminal:

```bash
curl localhost:5001/invocations -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"text": "The food was amazing."}]}'
```

```json
{"predictions": [{"label": "positive", "p_negative": 0.001, "p_neutral": 0.021, "p_positive": 0.978}]}
```

Blank or missing text returns HTTP 400.

## Deploy to Databricks

The bundle automates every step. To do it by hand instead, see
[Serve it manually](#serve-it-manually).

Needs a workspace with Unity Catalog, serverless jobs, and Model Serving; the
[Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install); and permission to
create a schema in an existing catalog. Serving and jobs are billed.

The bundle builds the wheel with the active Python, so activate the environment first.

```bash
source .venv/bin/activate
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

## Serve it manually

Add this repository to Databricks as a Git folder, then run one notebook, cell by cell. Nothing needs
to be installed on your computer. You need a workspace with Unity Catalog, serverless notebooks, and
Model Serving, and permission to create a schema in an existing catalog. Notebooks and serving are
billed.

**1. Add the repository.** In Databricks:

1. Select **Workspace** in the sidebar, and open your home folder.
2. Select **Create**, then **Git folder**.
3. In **Git repository URL**, enter `https://github.com/kunalprompt/sentiment-analysis.git`. Choose
   **GitHub** as the provider, and select **Create Git folder**.
4. Check the branch name shown by the folder. The code has to be on that branch.

The repository is public, so cloning it needs no credentials. Pushing changes back does.

**2. Open the notebook.** In the new folder, open
[notebooks/serve_manually](notebooks/serve_manually.py). Connect it to **Serverless**, then open the
**Environment** side pane and select environment version **6**.

**3. Run the cells in order.** They install the project, download the reviews, train and register the
model, and check its quality. When the **catalog** box appears at the top, type your catalog's name.
Stop if the quality check fails.

**4. Create the endpoint.** Run the notebook's deploy cell, or use the screens:

1. Select **Serving** in the sidebar, then **Create serving endpoint**.
2. In **Name**, enter `sentiment-manual`.
3. Under **Served entities**, select **Entity**, then **My models - Unity Catalog**. Pick
   `<catalog>.sentiment_manual.sentiment_analysis` and the version the notebook printed.
4. Choose **CPU** as the compute type and **Small** as the scale-out. Leave **Scale to zero** checked,
   so that it does not bill for compute while idle.
5. Select **Create**, and wait for the status to change from **Not ready** to **Ready**.

The deploy cell also sends test reviews and marks the version as `@champion`; the screens do not.

**5. Send it a review.** On the endpoint's page, select **Query endpoint** and paste:

```json
{"dataframe_records": [{"text": "The food was amazing."}, {"text": "Not worth the money."}]}
```

The answers should be `positive` and `negative`. The first request after an idle period is slow while
the endpoint starts up again.

**6. Clean up.** Delete the endpoint from its page when you no longer need it.

If the endpoint does not become ready, open its page and check the build and service logs.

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
| [notebooks/serve_manually.py](notebooks/serve_manually.py) | Manual release, step by step |
| [databricks.yml](databricks.yml), [resources/](resources/) | Job, schema, volume, experiment |

## Not included

- **Drift monitoring.** `--var log_payloads=true` logs requests and responses to Unity Catalog when
  the endpoint is first created, but nothing analyses them yet. The logs contain raw user text.
- **Canary traffic.** A rollout moves all traffic at once, after the new version is ready.
- **A transformer baseline.** It would probably do better on neutral reviews and negation, at a
  higher serving cost. That comparison has not been run.
