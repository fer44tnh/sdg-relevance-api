"""Evaluation: every Part 2 model is scored the same way.

Contract: a model produces, for each test text_id, one score per SDG (1-15). They are saved as
results/part2/preds_<model>.csv with columns text_id, p_sdg1..p_sdg15 (no texts). The top-1 prediction
is the SDG with the highest score (ties -> the lowest SDG number).

Contents:
    save_predictions / load_predictions / align      - the predictions file and joining it to the truth
    compute_metrics                                   - macro-F1 (main), accuracy, top-3, per-SDG P/R/F1, confusion
    bootstrap_ci / paired_bootstrap                   - 95% CIs by resampling test DOCUMENTS (cluster bootstrap)
    calibration                                       - ECE (10 bins) + reliability-diagram data for the top-1 prob
    time_inference / model_size_mb                    - seconds per 1,000 texts, size on disk
    write_metrics / write_comparison                  - results/part2/metrics_<model>.json, compare_<a>_vs_<b>.json

Macro-F1 averages the per-SDG F1 over the SDGs present in the true labels of the set being scored
(all 15 on the full test set; a bootstrap resample or a band may lack a rare SDG, which is then left out
rather than counted as F1 = 0). Precision/recall/F1 are 0 when undefined (sklearn's zero_division=0).
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SDGS = list(range(1, 16))
N_CLASSES = len(SDGS)
PROB_COLS = [f'p_sdg{k}' for k in SDGS]
BANDS = ['unanimous', 'clear', 'narrow']
RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results' / 'part2'

N_BOOT = 1000
SEED = 42
N_BINS = 10
TOP_K = 3
PROB_TOLERANCE = 1e-3  # rows of a probability model must sum to 1 within this


# ---------------------------------------------------------------- predictions file

def save_predictions(model_name, text_ids, scores, out_dir=RESULTS_DIR):
    """Write preds_<model>.csv: text_id + one score column per SDG. Returns the path."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(text_ids), N_CLASSES):
        raise ValueError(f'scores must have shape (n_texts, {N_CLASSES}), got {scores.shape}')
    if not np.isfinite(scores).all():
        raise ValueError('scores contain NaN or infinite values')
    df = pd.DataFrame(scores, columns=PROB_COLS)
    df.insert(0, 'text_id', list(text_ids))
    if df['text_id'].duplicated().any():
        raise ValueError('duplicate text_id in predictions')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'preds_{model_name}.csv'
    df.to_csv(path, index=False, float_format='%.6g')
    return path


def load_predictions(path):
    df = pd.read_csv(path, dtype={'text_id': str})
    missing = set(['text_id'] + PROB_COLS) - set(df.columns)
    if missing:
        raise ValueError(f'{path} is missing columns {sorted(missing)}')
    return df[['text_id'] + PROB_COLS]


def align(truth, preds):
    """Join predictions onto the truth (text_id, sdg, doi, agreement_band), in truth order.
    Every truth text_id needs exactly one prediction; extra predictions are an error too."""
    missing = set(truth['text_id']) - set(preds['text_id'])
    extra = set(preds['text_id']) - set(truth['text_id'])
    if missing or extra:
        raise ValueError(f'predictions do not match the test set: {len(missing)} missing, {len(extra)} extra')
    return truth[['text_id', 'sdg', 'doi', 'agreement_band']].merge(
        preds[['text_id'] + PROB_COLS], on='text_id', how='left', validate='one_to_one')


# ---------------------------------------------------------------- point metrics

def predict_labels(scores):
    """Top-1 SDG per row (ties -> lowest SDG number); 0 = no answer (a row with no positive score)."""
    scores = np.asarray(scores)
    return np.where(scores.max(axis=1) > 0, np.argmax(scores, axis=1) + 1, 0)


def top_k_hits(y_true, scores, k=TOP_K):
    """True where the true SDG is among the k highest scores (ties broken towards lower SDG numbers).
    An SDG with score 0 was not proposed by the model, so it never counts as a hit."""
    scores = np.asarray(scores)
    order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    proposed = np.take_along_axis(scores, order, axis=1) > 0
    return ((order + 1 == np.asarray(y_true)[:, None]) & proposed).any(axis=1)


def confusion(y_true, y_pred):
    """15 x 16 counts; rows = true SDG, columns = predicted SDG 1-15, then 'no answer' (y_pred = 0)."""
    y_pred = np.asarray(y_pred)
    col = np.where(y_pred > 0, y_pred - 1, N_CLASSES)
    idx = (np.asarray(y_true) - 1) * (N_CLASSES + 1) + col
    return np.bincount(idx, minlength=N_CLASSES * (N_CLASSES + 1)).reshape(N_CLASSES, N_CLASSES + 1)


def per_class_prf(cm):
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)[:N_CLASSES]  # 'no answer' counts in support only
    precision = np.divide(tp, predicted, out=np.zeros(N_CLASSES), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(N_CLASSES), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(N_CLASSES), where=denom > 0)
    return precision, recall, f1, support


def macro_f1_from_cm(cm):
    _, _, f1, support = per_class_prf(cm)
    present = support > 0
    return float(f1[present].mean()) if present.any() else float('nan')


def compute_metrics(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = predict_labels(scores)
    cm = confusion(y_true, y_pred)
    p, r, f1, support = per_class_prf(cm)
    result = {
        'n': int(len(y_true)),
        'macro_f1': macro_f1_from_cm(cm),
        'accuracy': float((y_pred == y_true).mean()),
        'top3_accuracy': float(top_k_hits(y_true, scores).mean()),
        'n_sdgs_in_macro': int((support > 0).sum()),
        'per_sdg': {str(k): {'precision': float(p[i]), 'recall': float(r[i]), 'f1': float(f1[i]),
                             'support': int(support[i])} for i, k in enumerate(SDGS)},
        'confusion_matrix': {'rows': 'true SDG 1-15', 'columns': 'predicted SDG 1-15', 'matrix': cm[:, :N_CLASSES].tolist()},
    }
    if (y_pred == 0).any():
        result['confusion_matrix']['no_answer'] = cm[:, N_CLASSES].tolist()
        result['n_no_answer'] = int((y_pred == 0).sum())
    return result


# ---------------------------------------------------------------- cluster bootstrap

def bootstrap_indices(groups, n_boot=N_BOOT, seed=SEED):
    """Yield n_boot arrays of row indices. Each resample draws as many documents as there are, with
    replacement, and takes ALL rows of each drawn document. Same groups + seed -> same resamples."""
    codes, _ = pd.factorize(pd.Series(groups))
    order = np.argsort(codes, kind='stable')
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rows_by_group = [order[s:s + c] for s, c in zip(starts, counts)]
    rng = np.random.default_rng(seed)
    n_groups = len(rows_by_group)
    for _ in range(n_boot):
        yield np.concatenate([rows_by_group[g] for g in rng.integers(0, n_groups, n_groups)])


def _resample_stats(y_true, scores, groups, n_boot, seed):
    y_true = np.asarray(y_true, dtype=int)
    y_pred, hits = predict_labels(scores), top_k_hits(y_true, scores)
    out = {'macro_f1': [], 'accuracy': [], 'top3_accuracy': [], 'per_sdg_f1': []}
    for idx in bootstrap_indices(groups, n_boot, seed):
        cm = confusion(y_true[idx], y_pred[idx])
        _, _, f1, support = per_class_prf(cm)
        out['macro_f1'].append(macro_f1_from_cm(cm))
        out['accuracy'].append((y_pred[idx] == y_true[idx]).mean())
        out['top3_accuracy'].append(hits[idx].mean())
        out['per_sdg_f1'].append(np.where(support > 0, f1, np.nan))  # absent SDG: no value, not 0
    return {k: np.asarray(v) for k, v in out.items()}


def _interval(estimate, samples):
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {'estimate': float(estimate), 'ci_low': float(lo), 'ci_high': float(hi)}


def bootstrap_ci(y_true, scores, groups, n_boot=N_BOOT, seed=SEED):
    """95% percentile CIs for macro-F1, accuracy, top-3 accuracy and per-SDG F1, resampling documents."""
    point = compute_metrics(y_true, scores)
    s = _resample_stats(y_true, scores, groups, n_boot, seed)
    return {
        'method': 'cluster bootstrap over documents (doi), percentile 95% CI',
        'n_boot': n_boot, 'seed': seed, 'n_documents': int(pd.Series(groups).nunique()),
        **{m: _interval(point[m], s[m]) for m in ('macro_f1', 'accuracy', 'top3_accuracy')},
        'per_sdg_f1': {str(k): _interval(point['per_sdg'][str(k)]['f1'], s['per_sdg_f1'][:, i])
                       for i, k in enumerate(SDGS) if point['per_sdg'][str(k)]['support'] > 0},
    }


def paired_bootstrap(y_true, scores_a, scores_b, groups, n_boot=N_BOOT, seed=SEED):
    """Difference A - B on the SAME document resamples (paired), for macro-F1, accuracy and top-3."""
    a = _resample_stats(y_true, scores_a, groups, n_boot, seed)
    b = _resample_stats(y_true, scores_b, groups, n_boot, seed)
    pa, pb = compute_metrics(y_true, scores_a), compute_metrics(y_true, scores_b)
    out = {'method': 'paired cluster bootstrap over documents (doi), percentile 95% CI of A - B',
           'n_boot': n_boot, 'seed': seed}
    for m in ('macro_f1', 'accuracy', 'top3_accuracy'):
        diff = a[m] - b[m]
        out[m] = {**_interval(pa[m] - pb[m], diff), 'share_resamples_a_better': float(np.mean(diff > 0))}
    return out


# ---------------------------------------------------------------- calibration

def check_probabilities(scores, tol=PROB_TOLERANCE):
    scores = np.asarray(scores, dtype=float)
    if (scores < -tol).any() or (scores > 1 + tol).any() or not np.allclose(scores.sum(axis=1), 1, atol=tol):
        raise ValueError('scores are not probabilities (each row must be in [0, 1] and sum to 1)')


def calibration(y_true, scores, is_probability=True, n_bins=N_BINS):
    """Expected calibration error of the top-1 probability, and the reliability-diagram table.

    ECE = sum over bins of (bin share of texts) x |accuracy in bin - mean confidence in bin|,
    with n_bins equal-width bins on [0, 1] (the last bin includes 1.0).
    """
    if not is_probability:
        return {'meaningful': False,
                'reason': 'scores are not probabilities (e.g. similarity scores), so calibration is not defined'}
    check_probabilities(scores)
    scores = np.asarray(scores, dtype=float)
    conf = scores.max(axis=1)
    correct = predict_labels(scores) == np.asarray(y_true)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_of = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    table, ece = [], 0.0
    for b in range(n_bins):
        mask = bin_of == b
        n = int(mask.sum())
        row = {'bin_low': float(edges[b]), 'bin_high': float(edges[b + 1]), 'n': n,
               'mean_confidence': float(conf[mask].mean()) if n else None,
               'accuracy': float(correct[mask].mean()) if n else None}
        if n:
            ece += n / len(conf) * abs(row['accuracy'] - row['mean_confidence'])
        table.append(row)
    return {'meaningful': True, 'n_bins': n_bins, 'ece': float(ece), 'reliability': table}


# ---------------------------------------------------------------- timing and size

def time_inference(predict_fn, texts):
    """Wall-clock time of predict_fn(texts) once; returns seconds and seconds per 1,000 texts."""
    t0 = time.perf_counter()
    predict_fn(texts)
    seconds = time.perf_counter() - t0
    return {'n_texts': len(texts), 'seconds': seconds, 'seconds_per_1000_texts': seconds * 1000 / len(texts)}


def model_size_mb(path):
    """Size on disk of a file, or of all files under a directory, in MB (1 MB = 1024**2 bytes)."""
    path = Path(path)
    if path.is_file():
        total = path.stat().st_size
    else:
        total = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
    return total / 1024 ** 2


# ---------------------------------------------------------------- write

def _arrays(aligned):
    return (aligned['sdg'].to_numpy(dtype=int), aligned[PROB_COLS].to_numpy(dtype=float),
            aligned['doi'].to_numpy(), aligned['agreement_band'].to_numpy())


def evaluate(truth, preds, is_probability=True, n_boot=N_BOOT, seed=SEED):
    """All metrics for one model: overall, per agreement band, CIs, calibration."""
    y, scores, groups, bands = _arrays(align(truth, preds))
    result = {'is_probability': is_probability,
              'overall': {**compute_metrics(y, scores), 'ci': bootstrap_ci(y, scores, groups, n_boot, seed),
                          'calibration': calibration(y, scores, is_probability)},
              'by_agreement_band': {}}
    for band in BANDS:
        m = bands == band
        if m.any():
            result['by_agreement_band'][band] = {
                **compute_metrics(y[m], scores[m]), 'ci': bootstrap_ci(y[m], scores[m], groups[m], n_boot, seed),
                'calibration': calibration(y[m], scores[m], is_probability)}
    return result


def write_metrics(model_name, truth, preds, is_probability=True, timing=None, size_mb=None, notes=None,
                  calibration_note=None, n_boot=N_BOOT, seed=SEED, out_dir=RESULTS_DIR):
    """Evaluate and write results/part2/metrics_<model>.json. Returns the metrics dict.
    calibration_note (e.g. 'approximate: ...') is attached to every calibration block."""
    metrics = {'model': model_name, **evaluate(truth, preds, is_probability, n_boot, seed),
               'timing': timing, 'model_size_mb': size_mb, 'notes': notes}
    if calibration_note:
        for block in [metrics['overall'], *metrics['by_agreement_band'].values()]:
            block['calibration']['note'] = calibration_note
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'metrics_{model_name}.json').write_text(json.dumps(metrics, indent=2))
    return metrics


def macro_f1_of(out_dir, model_name):
    """Test macro-F1 point estimate from metrics_<model>.json, or None if that model has not been run."""
    path = Path(out_dir) / f'metrics_{model_name}.json'
    return json.loads(path.read_text())['overall']['macro_f1'] if path.exists() else None


def write_comparison(name_a, name_b, truth, preds_a, preds_b, n_boot=N_BOOT, seed=SEED, out_dir=RESULTS_DIR):
    """Paired bootstrap A vs B on the same test set, overall and per agreement band
    -> results/part2/compare_<a>_vs_<b>.json."""
    y, sa, groups, bands = _arrays(align(truth, preds_a))
    _, sb, _, _ = _arrays(align(truth, preds_b))
    result = {'a': name_a, 'b': name_b, 'overall': paired_bootstrap(y, sa, sb, groups, n_boot, seed),
              'by_agreement_band': {}}
    for band in BANDS:
        m = bands == band
        if m.any():
            result['by_agreement_band'][band] = paired_bootstrap(y[m], sa[m], sb[m], groups[m], n_boot, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'compare_{name_a}_vs_{name_b}.json').write_text(json.dumps(result, indent=2))
    return result
