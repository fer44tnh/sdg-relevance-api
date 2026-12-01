"""Single CLI entry point for Part 2 classifiers.

Planned usage (from the repo root):
    python scripts/run_classifier.py --model tfidf|embed|zeroshot|setfit|llm

Trains (where applicable) and evaluates the chosen model, and writes predictions and metrics to results/
(IDs, labels, probabilities and metrics only, never excerpt text).
"""
