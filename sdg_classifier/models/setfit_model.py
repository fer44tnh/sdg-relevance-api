"""Model D (optional): SetFit few-shot fine-tuning of the model-B encoder (bge-small), CPU only.

    sample_few_shot     - N training excerpts per SDG from T0, stratified, seed 42. Samples are NESTED:
                          each SDG's rows are shuffled once with the seed and the first N are taken, so the
                          N=8 sample is inside N=16, which is inside N=32 (a cleaner learning curve)
    build_model         - SetFitModel from the encoder (logistic-regression head), max_seq_length 256
    train               - contrastive fine-tuning of the body on generated pairs + fitting the head;
                          num_iterations pairs per excerpt and per side, so cost grows linearly with N
    predict_proba_sdg   - (n, 15) array, column k-1 = SDG k
    save / load         - models/setfit_<encoder>_N<N>/ (gitignored)
    predict_top3        - [(sdg, prob), ...] for the API

Needs the optional `setfit` package (requirements-ml.txt); it is imported only inside the functions that
use it, so sampling and the predict wrapper are testable without it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sdg_classifier.evaluate import N_CLASSES, SDGS
from sdg_classifier.models import embeddings as emb

SEED = 42
N_GRID = [8, 16, 32, 64]
NUM_ITERATIONS = 5
BATCH_SIZE = 8  # pairs per step; 16 (SetFit's default) ran out of RAM on the 16 GB CPU machine
NUM_EPOCHS = 1

_cached = {}


def sample_few_shot(train, n_per_sdg, seed=SEED):
    """N rows per SDG (all of them if an SDG has fewer). Nested across N for a fixed seed."""
    rng = np.random.default_rng(seed)
    parts = []
    for sdg in SDGS:
        rows = train[train['sdg'] == sdg]
        order = rng.permutation(len(rows))  # drawn for every SDG, so each SDG's order is independent of N
        parts.append(rows.iloc[order[:n_per_sdg]])
    return pd.concat(parts).reset_index(drop=True)


def build_model(encoder_name='bge_small'):
    from setfit import SetFitModel
    model = SetFitModel.from_pretrained(emb.ENCODERS[encoder_name], device='cpu')
    model.model_body.max_seq_length = emb.MAX_SEQ_LENGTH
    return model


def train(model, texts, labels, num_iterations=NUM_ITERATIONS, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS,
          seed=SEED, trainer_cls=None, dataset_cls=None, args_cls=None):
    """Fine-tune `model` in place on (texts, labels) and return it.
    trainer_cls / dataset_cls / args_cls default to setfit.Trainer / datasets.Dataset /
    setfit.TrainingArguments (injected in tests, so they run without setfit)."""
    if trainer_cls is None:
        from setfit import Trainer as trainer_cls
    if dataset_cls is None:
        from datasets import Dataset as dataset_cls
    if args_cls is None:
        from setfit import TrainingArguments as args_cls
    args = args_cls(batch_size=batch_size, num_epochs=num_epochs, num_iterations=num_iterations,
                    seed=seed, max_length=emb.MAX_SEQ_LENGTH, report_to='none', save_strategy='no',
                    output_dir=str(emb.MODELS_DIR / 'setfit_checkpoints'),  # default is ./checkpoints in the repo
                    show_progress_bar=False)
    ds = dataset_cls.from_dict({'text': list(texts), 'label': [int(x) for x in labels]})
    trainer_cls(model=model, args=args, train_dataset=ds).train()
    return model


def predict_proba_sdg(model, texts, batch_size=32):
    """(n, 15) probabilities; columns follow the head's classes, so SDGs absent from training get 0."""
    proba = np.asarray(model.predict_proba(list(texts), batch_size=batch_size, as_numpy=True), dtype=float)
    classes = np.asarray(model.model_head.classes_, dtype=int)
    out = np.zeros((proba.shape[0], N_CLASSES))
    out[:, classes - 1] = proba
    return out


def model_dir(encoder_name, n_per_sdg, models_dir=emb.MODELS_DIR):
    return Path(models_dir) / f'setfit_{encoder_name}_N{n_per_sdg}'


def save(model, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    return path


def load(path):
    from setfit import SetFitModel
    model = SetFitModel.from_pretrained(str(path), device='cpu')
    model.model_body.max_seq_length = emb.MAX_SEQ_LENGTH
    return model


def predict_top3(text, model=None, encoder_name='bge_small', n_per_sdg=16, k=3):
    """[(sdg, prob), ...] for the k most probable SDGs, highest first (ties -> lower SDG number)."""
    if model is None:
        key = (encoder_name, n_per_sdg)
        if key not in _cached:
            _cached[key] = load(model_dir(encoder_name, n_per_sdg))
        model = _cached[key]
    p = predict_proba_sdg(model, [text])[0]
    top = np.argsort(-p, kind='stable')[:k]
    return [(SDGS[i], float(p[i])) for i in top]
