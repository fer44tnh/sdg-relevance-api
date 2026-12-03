"""Model C: zero-shot SDG scoring by embedding similarity. No training on OSDG labels at all.

    load_descriptions     - one text per SDG from prompts/sdg_description.json: "<name>: <UN goal statement>"
    similarity            - cosine similarity between excerpt vectors and the 15 description vectors
                            (both L2-normalised by the model-B encoder, so cosine = dot product)
    softmax / log_loss    - pseudo-probabilities softmax(similarity / tau) and their log-loss
    tune_tau              - the ONE fitted number: tau chosen on the validation set by log-loss
    predict_top3          - [(sdg, prob), ...] for the API

Because the descriptions are the UN goal statements, this measures what the encoder already knows about
the SDGs, not anything learned from the OSDG dataset. Tau only rescales the scores, so the ranking of
SDGs (hence macro-F1, accuracy, top-3) does not depend on it; tau only changes the probabilities, whose
calibration is therefore approximate (one parameter fitted on val).
"""

import json
from pathlib import Path

import joblib
import numpy as np

from sdg_classifier.evaluate import SDGS
from sdg_classifier.models import embeddings as emb

REPO = Path(__file__).resolve().parents[2]
DESCRIPTIONS_PATH = REPO / 'prompts' / 'sdg_description.json'
TAU_GRID = np.geomspace(0.001, 1.0, 301)

_cached = {}


def load_descriptions(path=DESCRIPTIONS_PATH):
    """{sdg: '<name>: <goal statement>'} for SDGs 1-15."""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    missing = [k for k in SDGS if str(k) not in raw]
    if missing:
        raise ValueError(f'descriptions missing for SDGs {missing}')
    return {k: f"{raw[str(k)]['name']}: {raw[str(k)]['description']}" for k in SDGS}


def embed_descriptions(encoder, descriptions):
    """(15, dim) unit vectors, row k-1 = SDG k."""
    return emb.encode(encoder, [descriptions[k] for k in SDGS])


def similarity(X, D):
    """Cosine similarity (n, 15); X and D must be L2-normalised."""
    return np.asarray(X, dtype=float) @ np.asarray(D, dtype=float).T


def softmax(S, tau):
    z = np.asarray(S, dtype=float) / tau
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_loss(y_true, P, eps=1e-15):
    """Mean negative log-probability of the true SDG."""
    p = np.asarray(P)[np.arange(len(y_true)), np.asarray(y_true, dtype=int) - 1]
    return float(-np.mean(np.log(np.clip(p, eps, 1.0))))


def tune_tau(S_val, y_val, taus=TAU_GRID):
    """Tau with the lowest validation log-loss. Returns (best_tau, [(tau, log_loss), ...]).
    Raises if the best tau is at the edge of the grid (the grid would need widening)."""
    curve = [(float(t), log_loss(y_val, softmax(S_val, t))) for t in taus]
    i = int(np.argmin([ll for _, ll in curve]))
    if i in (0, len(curve) - 1):
        raise ValueError(f'best tau {curve[i][0]} is at the edge of the grid; widen TAU_GRID')
    return curve[i][0], curve


def save_model(D, tau, encoder_name, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'encoder': encoder_name, 'description_vectors': np.asarray(D), 'tau': float(tau)}, path)
    return path


def model_path(encoder_name, models_dir=emb.MODELS_DIR):
    return Path(models_dir) / f'zeroshot_{encoder_name}.joblib'


def predict_proba_texts(texts, encoder, D, tau):
    return softmax(similarity(emb.encode(encoder, texts), D), tau)


def predict_top3(text, encoder_name='bge_small', encoder=None, D=None, tau=None, k=3):
    """[(sdg, prob), ...] for the k highest-scoring SDGs, highest first (ties -> lower SDG number)."""
    if encoder is None or D is None or tau is None:
        if encoder_name not in _cached:
            saved = joblib.load(model_path(encoder_name))
            _cached[encoder_name] = (emb.load_encoder(encoder_name), saved['description_vectors'], saved['tau'])
        enc_c, D_c, tau_c = _cached[encoder_name]
        encoder = encoder if encoder is not None else enc_c
        D = D if D is not None else D_c
        tau = tau if tau is not None else tau_c
    p = predict_proba_texts([text], encoder, D, tau)[0]
    top = np.argsort(-p, kind='stable')[:k]
    return [(SDGS[i], float(p[i])) for i in top]
