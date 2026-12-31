# Model card

**Model:** TF-IDF (unigrams and bigrams, up to 200,000 features) with multinomial logistic
regression and balanced class weights. English only.

**Intended use:** sorting and aggregating customer reviews, such as trends over time or a queue
for human follow-up. Not for decisions about individual people.

## Data

[Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full), pinned by revision and
checksum. Labels come from star ratings, not from annotators: 1–2 stars are negative, 3 neutral,
4–5 positive. Training uses a 100,000-review sample of the training split, and evaluation uses the
whole 50,000-review test split. Yelp's own dataset terms apply; check them before commercial use.

## Performance

| Class | Recall |
| --- | --- |
| Negative | 0.827 |
| Neutral | 0.617 |
| Positive | 0.829 |

Macro-F1 is 0.754, accuracy 0.786, and expected calibration error 0.040.

## Limitations

- **Neutral is unreliable.** Nearly four in ten neutral reviews are misclassified. Three-star
  reviews often mix praise and complaint, and the label is itself noisy. Balanced class weights
  raised neutral recall from 0.42 to 0.61 on validation data, and cost 1.4 points of accuracy.
- **Word order is mostly invisible.** Bigrams catch "not good" but not longer-range negation or
  sarcasm. The behavioural case it fails is "I was not disappointed at all, it was great."
- **Other domains are untested.** Expect worse results on support tickets, social posts, or
  product reviews. Text in other languages still gets a confident-looking label.
- **Probabilities reflect balanced classes.** They lean towards neutral compared with real
  frequencies. Recalibrate before using them as thresholds.
- **The test split is reused.** Every candidate is gated on the same reviews, so over many retrains
  the reported score will become slightly optimistic.
