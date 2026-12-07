"""Model B: sentence embeddings (free sentence-transformers encoder, CPU) + logistic regression.

    ENCODERS                      - short name -> Hugging Face id (bge_small: MIT licence; minilm: Apache-2.0)
    load_encoder / encode         - SentenceTransformer on CPU, max_seq_length 256, L2-normalised vectors
    embed_cached                  - embeddings for a list of text_ids, read from / added to
                                    cache/embeddings_<encoder>.npy + cache/embeddings_<encoder>_ids.csv
                                    (cache/ is gitignored; models B, C and D reuse the same vectors)
    fit_classifier / tune_C       - LogisticRegression(class_weight='balanced') on the vectors, C picked on val
    predict_proba_sdg             - (n, 15) array, column k-1 = SDG k
    save_model / predict_top3     - models/embed_lr_<encoder>_<version>.joblib (classifier + encoder name; gitignored)

sentence-transformers is imported only inside load_encoder, so everything else (and the tests, which use
a fake encoder) runs without it.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sdg_classifier.evaluate import N_CLASSES, SDGS, compute_metrics

ENCODERS = {'bge_small': 'BAAI/bge-small-en-v1.5', 'minilm': 'sentence-transformers/all-MiniLM-L6-v2'}
MAX_SEQ_LENGTH = 256
BATCH_SIZE = 32
C_GRID = [0.3, 1, 3, 10]
MAX_ITER = 2000

REPO = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO / 'cache'
MODELS_DIR = REPO / 'models'

_cached = {}


# ---------------------------------------------------------------- encoder

def load_encoder(name):
    """SentenceTransformer for ENCODERS[name] on CPU (downloads the weights on first use)."""
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ENCODERS[name], device='cpu')
    enc.max_seq_length = MAX_SEQ_LENGTH
    return enc


def encode(encoder, texts, batch_size=BATCH_SIZE, show_progress_bar=False):
    """(n, dim) float32 array of unit-length vectors."""
    vecs = encoder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=show_progress_bar)
    return np.asarray(vecs, dtype=np.float32)


def encoder_size_mb(name):
    """Size of the encoder files in the local Hugging Face cache (no download)."""
    from huggingface_hub import snapshot_download
    from sdg_classifier.evaluate import model_size_mb
    return model_size_mb(snapshot_download(ENCODERS[name], local_files_only=True))


# ---------------------------------------------------------------- cache

def cache_paths(name, cache_dir=CACHE_DIR):
    cache_dir = Path(cache_dir)
    return cache_dir / f'embeddings_{name}.npy', cache_dir / f'embeddings_{name}_ids.csv'


def embed_cached(name, text_ids, texts, encoder=None, cache_dir=CACHE_DIR, show_progress_bar=False):
    """Vectors for text_ids (same order). Ids already in the cache are read from it; the rest are
    encoded (loading the encoder only if needed) and appended to the cache."""
    vec_path, id_path = cache_paths(name, cache_dir)
    if vec_path.exists() and id_path.exists():
        cached_ids = pd.read_csv(id_path, dtype={'text_id': str})['text_id'].tolist()
        cached_vecs = np.load(vec_path)
        if len(cached_ids) != len(cached_vecs):
            raise ValueError(f'{vec_path} and {id_path} are not aligned: delete both and re-embed')
    else:
        cached_ids, cached_vecs = [], None
    pos = {t: i for i, t in enumerate(cached_ids)}

    text_ids, texts = list(text_ids), list(texts)
    todo = [i for i, t in enumerate(text_ids) if t not in pos]
    if todo:
        encoder = encoder if encoder is not None else load_encoder(name)
        new = encode(encoder, [texts[i] for i in todo], show_progress_bar=show_progress_bar)
        new_ids = [text_ids[i] for i in todo]
        cached_vecs = new if cached_vecs is None else np.vstack([cached_vecs, new])
        for j, t in enumerate(new_ids, start=len(cached_ids)):
            pos[t] = j
        cached_ids = cached_ids + new_ids
        vec_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vec_path, cached_vecs)
        pd.DataFrame({'text_id': cached_ids}).to_csv(id_path, index=False)
    return cached_vecs[[pos[t] for t in text_ids]]


# ---------------------------------------------------------------- classifier

def fit_classifier(X, y, C=1.0):
    return LogisticRegression(C=C, class_weight='balanced', max_iter=MAX_ITER).fit(X, np.asarray(y, dtype=int))


def predict_proba_sdg(clf, X):
    proba = clf.predict_proba(X)
    out = np.zeros((proba.shape[0], N_CLASSES))
    out[:, np.asarray(clf.classes_, dtype=int) - 1] = proba
    return out


def tune_C(X_train, y_train, X_val, y_val, Cs=C_GRID):
    """One fit per C on train, macro-F1 on val. Returns (best_C, best_clf, rows); ties -> smaller C."""
    rows, clfs = [], {}
    for C in Cs:
        t0 = time.perf_counter()
        clf = fit_classifier(X_train, y_train, C)
        fit_s = time.perf_counter() - t0
        m = compute_metrics(np.asarray(y_val), predict_proba_sdg(clf, X_val))
        n_iter = int(np.max(clf.n_iter_))
        rows.append({'C': C, 'val_macro_f1': m['macro_f1'], 'val_accuracy': m['accuracy'],
                     'fit_seconds': fit_s, 'n_iter': n_iter, 'converged': n_iter < MAX_ITER})
        clfs[C] = clf
    best = max(rows, key=lambda r: (r['val_macro_f1'], -r['C']))
    return best['C'], clfs[best['C']], rows


# ---------------------------------------------------------------- save / predict (API)

def model_path(name, version='T0', models_dir=MODELS_DIR):
    return Path(models_dir) / f'embed_lr_{name}_{version}.joblib'


def save_model(clf, name, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'encoder': name, 'classifier': clf}, path)
    return path


def predict_proba_texts(texts, encoder, clf):
    """Encode texts (no cache) and classify: what inference costs for new text."""
    return predict_proba_sdg(clf, encode(encoder, texts))


def predict_top3(text, name='bge_small', version='T0', encoder=None, clf=None, k=3):
    """[(sdg, prob), ...] for the k most probable SDGs, highest first (ties -> lower SDG number).
    Without encoder/clf, loads them once (encoder from the HF cache, classifier from models/)."""
    if clf is None or encoder is None:
        key = (name, version)
        if key not in _cached:
            _cached[key] = (load_encoder(name), joblib.load(model_path(name, version))['classifier'])
        encoder = encoder if encoder is not None else _cached[key][0]
        clf = clf if clf is not None else _cached[key][1]
    p = predict_proba_texts([text], encoder, clf)[0]
    top = np.argsort(-p, kind='stable')[:k]
    return [(SDGS[i], float(p[i])) for i in top]
