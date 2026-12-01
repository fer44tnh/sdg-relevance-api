"""Part 2: multi-class SDG classifier (text in -> top-3 SDGs with probabilities).

Separate from Part 1 (sdg_api, the GPT-4.1 relevance judge), which this package does not touch.
Everything here runs on CPU with free models; heavy dependencies are in requirements-ml.txt.

Modules:
    data      - load the OSDG file, construct multi-class labels, document-level train/val/test split
    evaluate  - metrics, bootstrap confidence intervals, calibration, timing
    models/   - one module per approach (tfidf, embeddings, zeroshot, setfit, local_llm)
"""
