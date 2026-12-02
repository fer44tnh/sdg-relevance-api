"""Model A: TF-IDF features + logistic regression (scikit-learn). CPU only.

    build_pipeline(C)          - TfidfVectorizer (1-2 grams) + LogisticRegression(class_weight='balanced')
    fit / predict_proba_sdg    - train; scores as an (n, 15) array, columns SDG 1..15
    tune_C                     - pick C on the validation set by macro-F1
    training_subset            - the training-threshold experiment: T0..T3 filter the TRAINING set only
    top_terms                  - highest-weight terms per SDG (sanity check)
    save_model / load_model    - joblib file under models/ (gitignored)
    predict_top3(text)         - [(sdg, prob), ...] for the API

Fitting is deterministic (lbfgs, no random state involved), so the model fitted during tuning with the
chosen C IS the train-only refit; val is never used for fitting.
"""

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sdg_classifier.evaluate import N_CLASSES, SDGS, compute_metrics

C_GRID = [0.3, 1, 3, 10]
MAX_ITER = 2000
MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'tfidf_lr.joblib'

# Training-threshold experiment: minimum human agreement for a TRAINING excerpt (val/test unchanged).
# agreement = |pos - neg| / (pos + neg); for accepted excerpts agreement >= 0.75 <=> pos >= 7 x neg.
THRESHOLDS = {'T0': 0.0, 'T1': 0.33, 'T2': 0.5, 'T3': 0.75}
_EPS = 1e-9  # so a stored 0.75 (or 0.5) is not lost to floating-point rounding

_cached_model = None


def build_pipeline(C=1.0):
    return Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.9,
                                  strip_accents='unicode', lowercase=True)),
        ('lr', LogisticRegression(C=C, class_weight='balanced', max_iter=MAX_ITER)),
    ])


def fit(texts, y, C=1.0):
    return build_pipeline(C).fit(list(texts), np.asarray(y, dtype=int))


def predict_proba_sdg(model, texts):
    """Probabilities as an (n, 15) array, column k-1 = SDG k (0 for an SDG absent from training)."""
    proba = model.predict_proba(list(texts))
    out = np.zeros((proba.shape[0], N_CLASSES))
    out[:, np.asarray(model.classes_, dtype=int) - 1] = proba
    return out


def training_subset(train, threshold):
    """Training rows with agreement >= threshold (T0 = 0 keeps everything)."""
    return train[train['agreement'] >= threshold - _EPS]


def tune_C(train, val, Cs=C_GRID):
    """Fit one model per C on `train`, score macro-F1 on `val`. Returns (best_C, best_model, rows).
    Ties on val macro-F1 go to the smaller C (stronger regularisation)."""
    rows, models = [], {}
    for C in Cs:
        t0 = time.perf_counter()
        model = fit(train['text'], train['sdg'], C)
        fit_s = time.perf_counter() - t0
        m = compute_metrics(val['sdg'].to_numpy(), predict_proba_sdg(model, val['text']))
        n_iter = int(np.max(model.named_steps['lr'].n_iter_))
        rows.append({'C': C, 'val_macro_f1': m['macro_f1'], 'val_accuracy': m['accuracy'],
                     'fit_seconds': fit_s, 'n_iter': n_iter, 'converged': n_iter < MAX_ITER,
                     'n_features': len(model.named_steps['tfidf'].vocabulary_)})
        models[C] = model
    best = max(rows, key=lambda r: (r['val_macro_f1'], -r['C']))
    return best['C'], models[best['C']], rows


def top_terms(model, n=20):
    """Rows (sdg, rank, term, weight): the n terms with the largest LR coefficient for each SDG."""
    vocab = model.named_steps['tfidf'].get_feature_names_out()
    lr = model.named_steps['lr']
    rows = []
    for k, coef in zip(lr.classes_, lr.coef_):
        for rank, j in enumerate(np.argsort(-coef, kind='stable')[:n], start=1):
            rows.append({'sdg': int(k), 'rank': rank, 'term': vocab[j], 'weight': float(coef[j])})
    return rows


def save_model(model, path=MODEL_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_top3(text, model=None, k=3):
    """[(sdg, prob), ...] for the k most probable SDGs, highest first (ties -> lower SDG number).
    Without `model`, loads models/tfidf_lr.joblib once and reuses it."""
    global _cached_model
    if model is None:
        if _cached_model is None:
            _cached_model = load_model()
        model = _cached_model
    p = predict_proba_sdg(model, [text])[0]
    top = np.argsort(-p, kind='stable')[:k]
    return [(SDGS[i], float(p[i])) for i in top]
