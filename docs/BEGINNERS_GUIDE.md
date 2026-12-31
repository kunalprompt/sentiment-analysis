# Beginner's guide

This guide assumes no machine learning or Databricks knowledge. For setup commands, see the
[README](../README.md).

## What the project does

You give it a customer review. It tells you whether the review is **negative**, **neutral**, or
**positive**, and how sure it is:

> "The food was amazing." → positive (98% sure)

A business with thousands of reviews could use this to see trends, or to find unhappy customers
quickly, without someone reading every review.

## How the model works

A **model** is a program that learned its rules from examples instead of having them written by hand.
This one learned from 100,000 Yelp reviews. The star rating told it the right answer for each:
1–2 stars is negative, 3 is neutral, and 4–5 is positive.

**Step 1: turn text into numbers.** The model lists the words and two-word phrases in the review.
Rare, telling words like "delicious" count for more than words found everywhere, like "the". This
technique is called **TF-IDF**.

**Step 2: add up the evidence.** During training, the model learned a weight for each word and each
answer. These are real weights from the trained model:

| Word or phrase | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| amazing | -6.7 | -1.3 | **+8.0** |
| terrible | **+5.3** | -0.6 | -4.7 |
| average | +0.2 | **+3.9** | -4.1 |
| not good | **+5.3** | -2.0 | -3.3 |

It combines the weights for the words in the review, turns the totals into percentages, and picks
the highest. This is called **logistic regression**.

### Where it goes wrong

The model counts words; it does not understand sentences.

- "I was not disappointed at all, it was great." → **negative**, which is wrong. "Not" and
  "disappointed" usually appear in complaints, and here they outweigh "great".
- "The food was good." → **neutral**. That looks odd, but "good" on its own is common in three-star
  reviews. Happy customers tend to write "great" or "amazing".

Overall it is right about 79 times in 100. It is weakest on neutral reviews, where it finds about
62 in 100.

## From training to a live service

Training a model is only part of the job. People also need to be able to use it, and a bad new
version must not replace a good one. The project does this in four steps:

1. **Download** the reviews, and check that the files are not damaged.
2. **Train** a new model. It is called the **challenger**: new, and not yet trusted.
3. **Gate**: an exam. The challenger is tested on 50,000 reviews it has never seen. It must reach a
   minimum score, and must not be worse than the **champion**, the model in use now.
4. **Deploy**: put the challenger online and ask it two easy questions. If it answers correctly it
   becomes the champion. If not, the old model is put back.

Two tools do much of the work:

- **MLflow** is the record keeper. It stores every model, its settings, and its scores.
- **Databricks** is the cloud platform. It runs the four steps and hosts the finished model at a web
  address (an **endpoint**) that other programs can send reviews to.

## What is in each folder

```
sentiment-analysis/
├── src/sentiment_analysis/     The program itself
│   ├── labels.py               The three possible answers
│   ├── data.py                 Step 1: download and clean the reviews
│   ├── model.py                The model, and what it accepts and returns
│   ├── pipeline.py             Steps 2 and 3: train and gate
│   ├── evaluation.py           How scores are calculated, and the pass marks
│   ├── deploy.py               Step 4: put a model online, or restore the old one
│   ├── registry.py             Keeps track of the challenger and champion
│   ├── cli.py                  The `sentiment` command you type
│   └── serving_entrypoint.py   Tells MLflow how to start the model
├── tests/                      Automatic checks that the code behaves correctly
├── notebooks/                  Run the steps yourself inside Databricks
├── resources/                  Databricks setup: the job and its storage
├── databricks.yml              Main Databricks settings (test and live versions)
├── Makefile                    Shortcuts such as `make train`
├── pyproject.toml              The Python libraries the project needs
├── .github/workflows/ci.yml    Runs the checks on GitHub when code changes
├── README.md                   Overview and instructions
└── MODEL_CARD.md               What the model is good and bad at
```

`data/`, `mlruns/`, and `mlflow.db` appear after training. They hold downloads and results on your
computer, and are not saved to Git.

## Where to start reading

1. [labels.py](../src/sentiment_analysis/labels.py): a few lines, the three answers.
2. [model.py](../src/sentiment_analysis/model.py): the model described above.
3. [evaluation.py](../src/sentiment_analysis/evaluation.py): the exam, with its test sentences near
   the top.
4. [pipeline.py](../src/sentiment_analysis/pipeline.py): how the pieces are joined.

To experiment, run `make install` and `make train`, then try your own sentences:

```bash
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
.venv/bin/sentiment predict "The food was good." "Not worth the money."
```
