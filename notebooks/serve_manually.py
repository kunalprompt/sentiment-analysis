# Databricks notebook source
# MAGIC %md
# MAGIC # Serve the sentiment model manually
# MAGIC
# MAGIC Run this from a Databricks Git folder containing the whole repository. Before you start, open the
# MAGIC **Environment** side pane and select environment version **6**.
# MAGIC
# MAGIC Run the cells one at a time, so that you can check each step.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install the project from this repository

# COMMAND ----------

# MAGIC %pip install ..

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose where the model and data live
# MAGIC
# MAGIC Run the next cell, then type your catalog's name in the **catalog** box at the top of the notebook.
# MAGIC You need permission to create a schema in it.

# COMMAND ----------

dbutils.widgets.text("catalog", "")

# COMMAND ----------

import logging
from pathlib import Path

from sentiment_analysis.data import download
from sentiment_analysis.evaluation import Thresholds
from sentiment_analysis.pipeline import TrainConfig, gate, train

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logging.getLogger("py4j").setLevel(logging.WARNING)

catalog = dbutils.widgets.get("catalog").strip()
if not catalog:
    raise ValueError("Type a catalog name in the box at the top of the notebook, then rerun")

schema = "sentiment_manual"
model_name = f"{catalog}.{schema}.sentiment_analysis"
data_dir = Path(f"/Volumes/{catalog}/{schema}/raw")
user = spark.sql("SELECT current_user()").first()[0]

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
spark.sql(f"CREATE VOLUME IF NOT EXISTS `{catalog}`.`{schema}`.`raw`")
print(f"Model: {model_name}\nData:  {data_dir}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Download the reviews (about 320 MB)

# COMMAND ----------

download(data_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train and register the model

# COMMAND ----------

version = train(data_dir, model_name, f"/Users/{user}/sentiment-manual", TrainConfig())
print(f"Registered {model_name} version {version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Check its quality
# MAGIC
# MAGIC This cell fails if the model is not good enough to serve. Do not continue if it does.

# COMMAND ----------

gate(data_dir, model_name, Thresholds(), version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Create the endpoint
# MAGIC
# MAGIC **This starts a billed resource.** Either follow the **Serving** screen steps in the README, or run
# MAGIC the next cell. The cell also sends test reviews and marks the version as `@champion`. The first run
# MAGIC is slow, because Databricks builds a container for the model.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

from sentiment_analysis.deploy import EndpointConfig, deploy, query

endpoint = "sentiment-manual"
deploy(WorkspaceClient(), model_name, EndpointConfig(endpoint), version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Try it

# COMMAND ----------

query(WorkspaceClient(), endpoint, ["The food was amazing.", "Not worth the money."])
