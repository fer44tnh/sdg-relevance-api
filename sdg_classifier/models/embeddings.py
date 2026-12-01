"""Sentence embeddings (free sentence-transformers model, CPU) + a linear classifier on top.

Embeddings are cached locally (cache/, never committed) so the encoder runs once per excerpt.
"""
