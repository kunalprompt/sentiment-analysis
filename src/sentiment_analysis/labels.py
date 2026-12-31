"""The label space shared by training, serving, and evaluation."""

NEGATIVE, NEUTRAL, POSITIVE = "negative", "neutral", "positive"

# Alphabetical, matching the order scikit-learn gives `classes_`.
LABELS = (NEGATIVE, NEUTRAL, POSITIVE)
