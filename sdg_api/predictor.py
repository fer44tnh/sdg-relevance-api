"""The multi-class SDG classifier behind POST /predict (Part 2, model A: TF-IDF + logistic regression).

This file knows nothing about HTTP. api.py loads the model once at startup, from a joblib file with
load_predictor() or from the MLflow Model Registry with load_predictor_from_registry(); if that fails,
/predict answers 503 and the rest of the API keeps working.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import joblib

from sdg_classifier.models.tfidf import predict_top3

from .config import SDG_DESCRIPTIONS, VALID_SDGS


class ModelUnavailable(Exception):
    """The model file is missing, unreadable, or not a text classifier over SDGs 1-15."""


@dataclass(frozen=True)
class Predictor:
    model: object
    name: str        # the file name without extension, e.g. 'tfidf_lr'
    version: str     # 'sha256:' + first 12 hex digits of the file: changes whenever the file changes

    def top3(self, text):
        return [{'sdg': sdg, 'name': SDG_DESCRIPTIONS[str(sdg)]['name'], 'probability': p}
                for sdg, p in predict_top3(text, model=self.model, k=3)]


def file_version(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return 'sha256:' + h.hexdigest()[:12]


def _check(model, label):
    """The model must be a text classifier over SDGs 1-15 that accepts raw text."""
    classes = getattr(model, 'classes_', None)
    if not hasattr(model, 'predict_proba') or classes is None or not set(map(int, classes)) <= set(VALID_SDGS):
        raise ModelUnavailable(f'{label} is not a classifier over SDGs {VALID_SDGS[0]}-{VALID_SDGS[-1]}')
    try:
        model.predict_proba(['smoke test'])   # must accept raw text (an embeddings-only model would fail here)
    except Exception as exc:
        raise ModelUnavailable(f'{label} does not accept raw text: {type(exc).__name__}: {exc}') from exc


def load_predictor(path):
    """Load and check the model. Raises ModelUnavailable with a readable reason instead of crashing."""
    path = Path(path)
    if not path.is_file():
        raise ModelUnavailable(f'model file not found: {path.name}. Train it with '
                               '`python scripts/run_classifier.py --model tfidf`, or set SDG_CLASSIFIER_MODEL_PATH.')
    try:
        model = joblib.load(path)
    except Exception as exc:   # corrupt file, incompatible scikit-learn version, ...
        raise ModelUnavailable(f'could not load {path.name}: {type(exc).__name__}: {exc}') from exc
    _check(model, path.name)
    return Predictor(model=model, name=path.stem, version=file_version(path))


def load_predictor_from_registry(uri):
    """Load the model from the MLflow Model Registry, e.g. 'models:/sdg-classifier@production'.

    The version reported by /predict and /health is the registry version the alias pointed to at startup
    (e.g. 'sdg-classifier/v3'), so every answer can be traced to one registered model."""
    try:
        from mlops import registry
    except ImportError as exc:
        raise ModelUnavailable(f'SDG_CLASSIFIER_MODEL_URI is set but MLflow is not installed '
                               f'(pip install -r requirements-mlops.txt): {exc}') from exc
    try:
        model, version = registry.load(uri)
    except Exception as exc:   # unknown alias or version, server down, bad URI, ...
        raise ModelUnavailable(f'could not load {uri} from the MLflow registry: {type(exc).__name__}: {exc}') from exc
    _check(model, uri)
    return Predictor(model=model, name=version.split('/')[0], version=version)


def truncate(text, max_chars):
    """(text, warning): text cut to max_chars characters; warning is None when nothing was cut."""
    if len(text) <= max_chars:
        return text, None
    return text[:max_chars], (f'text was truncated: it had {len(text):,} characters and only the first '
                              f'{max_chars:,} were used')
