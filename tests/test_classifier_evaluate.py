"""Tests for sdg_classifier.evaluate on toy predictions with hand-computed answers (no data, no models)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from sdg_classifier import evaluate as ev
from sdg_classifier.data import load_split


def one_hot(labels, value=1.0):
    """Scores with `value` on the given SDG and the rest spread evenly so each row sums to 1."""
    s = np.full((len(labels), 15), (1 - value) / 14)
    s[np.arange(len(labels)), np.asarray(labels) - 1] = value
    return s


def toy_truth(y, docs=None, bands=None):
    n = len(y)
    return pd.DataFrame({'text_id': [f't{i}' for i in range(n)], 'sdg': y,
                         'doi': docs if docs is not None else [f'd{i // 2}' for i in range(n)],
                         'agreement_band': bands if bands is not None else ['unanimous'] * n})


def preds_frame(truth, scores):
    df = pd.DataFrame(scores, columns=ev.PROB_COLS)
    df.insert(0, 'text_id', truth['text_id'].values)
    return df


# ---------------------------------------------------------------- point metrics, known by hand

def test_perfect_classifier():
    y = np.array([1, 2, 3, 15, 15, 7])
    m = ev.compute_metrics(y, one_hot(y))
    assert m['macro_f1'] == 1.0 and m['accuracy'] == 1.0 and m['top3_accuracy'] == 1.0
    assert m['n_sdgs_in_macro'] == 5  # SDGs 1, 2, 3, 7, 15
    assert np.trace(np.array(m['confusion_matrix']['matrix'])) == len(y)


def test_always_wrong_classifier():
    y = np.array([1, 2, 3, 4, 5, 6])
    scores = np.ones((len(y), 15))
    scores[np.arange(len(y)), y - 1] = 0.0  # true SDG gets the LOWEST score: wrong at top-1 and top-3
    m = ev.compute_metrics(y, scores)
    assert m['macro_f1'] == 0.0 and m['accuracy'] == 0.0 and m['top3_accuracy'] == 0.0


def test_fixed_confusion_by_hand():
    # true 1,1,2,2 ; predicted 1,2,2,2
    # SDG 1: P = 1/1, R = 1/2 -> F1 = 2/3 ;  SDG 2: P = 2/3, R = 2/2 -> F1 = 0.8 ; macro = 0.7333...
    y, pred = np.array([1, 1, 2, 2]), np.array([1, 2, 2, 2])
    m = ev.compute_metrics(y, one_hot(pred, 0.6))
    assert m['accuracy'] == 0.75
    assert m['per_sdg']['1'] == {'precision': 1.0, 'recall': 0.5, 'f1': pytest.approx(2 / 3), 'support': 2}
    assert m['per_sdg']['2']['precision'] == pytest.approx(2 / 3) and m['per_sdg']['2']['f1'] == pytest.approx(0.8)
    assert m['macro_f1'] == pytest.approx((2 / 3 + 0.8) / 2)
    cm = np.array(m['confusion_matrix']['matrix'])
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm[1, 1] == 2 and cm.sum() == 4


def test_top3_accuracy_by_hand():
    y = np.array([1, 1])
    scores = np.zeros((2, 15))
    scores[0, [4, 5, 0]] = [0.5, 0.3, 0.2]   # true SDG 1 is 3rd -> hit
    scores[1, [4, 5, 6, 0]] = [0.4, 0.3, 0.2, 0.1]  # true SDG 1 is 4th -> miss
    assert ev.compute_metrics(y, scores)['top3_accuracy'] == 0.5


def test_macro_f1_matches_sklearn_on_random_data():
    rng = np.random.default_rng(0)
    y = rng.integers(1, 16, 500)
    scores = rng.random((500, 15))
    pred = ev.predict_labels(scores)
    expected = f1_score(y, pred, labels=sorted(set(y)), average='macro', zero_division=0)
    assert ev.compute_metrics(y, scores)['macro_f1'] == pytest.approx(expected)


# ---------------------------------------------------------------- bootstrap

def noisy_case(n_docs=60, per_doc=5, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 16, n_docs * per_doc)
    pred = np.where(rng.random(len(y)) < 0.6, y, rng.integers(1, 16, len(y)))
    groups = np.repeat([f'd{i}' for i in range(n_docs)], per_doc)
    return y, one_hot(pred, 0.7), groups


def test_bootstrap_ci_contains_point_estimate():
    y, scores, groups = noisy_case()
    ci = ev.bootstrap_ci(y, scores, groups, n_boot=300)
    for m in ('macro_f1', 'accuracy', 'top3_accuracy'):
        assert ci[m]['ci_low'] <= ci[m]['estimate'] <= ci[m]['ci_high']
        assert ci[m]['ci_low'] < ci[m]['ci_high']


def test_bootstrap_resamples_whole_documents_and_is_reproducible():
    groups = np.array(['a', 'a', 'a', 'b', 'c', 'c'])
    for idx in ev.bootstrap_indices(groups, n_boot=50, seed=3):
        counts = np.bincount(idx, minlength=6)
        assert counts[0] == counts[1] == counts[2] and counts[4] == counts[5]  # documents are never split
        assert counts[0] + counts[3] + counts[4] == 3  # 3 documents drawn per resample
    first = [i.tolist() for i in ev.bootstrap_indices(groups, 10, 42)]
    assert first == [i.tolist() for i in ev.bootstrap_indices(groups, 10, 42)]


def test_paired_bootstrap():
    y, scores, groups = noisy_case()
    same = ev.paired_bootstrap(y, scores, scores, groups, n_boot=200)
    assert same['macro_f1']['estimate'] == 0 and same['macro_f1']['ci_low'] == same['macro_f1']['ci_high'] == 0
    better = ev.paired_bootstrap(y, one_hot(y), scores, groups, n_boot=200)
    assert better['macro_f1']['ci_low'] > 0 and better['macro_f1']['share_resamples_a_better'] == 1.0


# ---------------------------------------------------------------- calibration

def test_ece_zero_when_perfectly_calibrated():
    y = np.array([3] * 10)
    assert ev.calibration(y, one_hot(y, 1.0))['ece'] == 0.0           # confidence 1, always right
    pred = np.array([3] * 8 + [4] * 2)                                  # confidence 0.8, right 8 of 10
    assert ev.calibration(y, one_hot(pred, 0.8))['ece'] == pytest.approx(0.0)


def test_ece_known_value_and_reliability_table():
    y = np.array([3] * 10)
    pred = np.array([3] * 5 + [4] * 5)  # confidence 0.9, right half the time -> ECE = |0.5 - 0.9| = 0.4
    cal = ev.calibration(y, one_hot(pred, 0.9))
    assert cal['ece'] == pytest.approx(0.4)
    assert len(cal['reliability']) == 10 and sum(b['n'] for b in cal['reliability']) == 10
    assert cal['reliability'][9]['n'] == 10 and cal['reliability'][9]['accuracy'] == 0.5


def test_calibration_not_meaningful_for_scores_and_rejects_non_probabilities():
    y = np.array([1, 2])
    scores = np.array([[0.9] * 15, [0.2] * 15])  # similarity-like scores
    assert ev.calibration(y, scores, is_probability=False)['meaningful'] is False
    with pytest.raises(ValueError):
        ev.calibration(y, scores, is_probability=True)


# ---------------------------------------------------------------- files, timing, write

def test_save_and_load_predictions(tmp_path):
    path = ev.save_predictions('toy', ['a', 'b'], one_hot([1, 2]), out_dir=tmp_path)
    df = ev.load_predictions(path)
    assert path.name == 'preds_toy.csv' and list(df.columns) == ['text_id'] + ev.PROB_COLS
    with pytest.raises(ValueError):
        ev.save_predictions('bad', ['a'], np.ones((1, 14)), out_dir=tmp_path)


def test_align_rejects_missing_predictions():
    truth = toy_truth([1, 2, 3])
    with pytest.raises(ValueError):
        ev.align(truth, preds_frame(truth, one_hot([1, 2, 3])).iloc[:2])


def test_timing_and_size(tmp_path, monkeypatch):
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(ev.time, 'perf_counter', lambda: next(clock))
    t = ev.time_inference(lambda texts: None, ['x'] * 500)
    assert t['seconds'] == 2.5 and t['seconds_per_1000_texts'] == 5.0
    (tmp_path / 'm.bin').write_bytes(b'0' * 1024 ** 2)
    assert ev.model_size_mb(tmp_path / 'm.bin') == 1.0 and ev.model_size_mb(tmp_path) == 1.0


def test_write_metrics_and_comparison(tmp_path):
    y, scores, groups = noisy_case(n_docs=30)
    bands = np.array(['unanimous', 'clear', 'narrow'])[np.arange(len(y)) % 3]
    truth = toy_truth(y, docs=groups, bands=bands)
    m = ev.write_metrics('toy', truth, preds_frame(truth, scores), timing={'seconds_per_1000_texts': 1.0},
                         n_boot=100, out_dir=tmp_path)
    saved = json.loads((tmp_path / 'metrics_toy.json').read_text())
    assert saved['overall']['macro_f1'] == m['overall']['macro_f1']
    assert sum(saved['by_agreement_band'][b]['n'] for b in ev.BANDS) == len(y)
    assert saved['overall']['calibration']['meaningful'] is True
    c = ev.write_comparison('toy', 'perfect', truth, preds_frame(truth, scores), preds_frame(truth, one_hot(y)),
                            n_boot=100, out_dir=tmp_path)
    assert (tmp_path / 'compare_toy_vs_perfect.json').exists() and c['overall']['macro_f1']['ci_high'] < 0
    assert set(c['by_agreement_band']) == set(ev.BANDS)


def test_load_split(tmp_path):
    osdg = pd.DataFrame({'doi': ['d1', 'd1', 'd2'], 'text_id': ['a', 'b', 'c'], 'text': ['x', 'y', 'z'],
                         'sdg': [1, 2, 3], 'labels_negative': [0, 1, 0], 'labels_positive': [3, 2, 1],
                         'agreement': [1.0, 1 / 3, 1.0]})
    osdg.to_csv(tmp_path / 'osdg.csv', sep='\t', index=False)
    pd.DataFrame({'text_id': ['c', 'a']}).to_csv(tmp_path / 'test_ids.csv', index=False)
    out = load_split(tmp_path / 'osdg.csv', 'test', splits_dir=tmp_path)
    assert list(out['text_id']) == ['c', 'a'] and list(out['agreement_band']) == ['unanimous', 'unanimous']
