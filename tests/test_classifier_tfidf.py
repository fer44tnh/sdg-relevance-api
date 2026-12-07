"""Tests for model A (TF-IDF + logistic regression) on a tiny synthetic corpus. No data, no downloads."""

import numpy as np
import pandas as pd
import pytest

from sdg_classifier.models import tfidf

TOPIC_WORDS = {1: ['poverty', 'income', 'poor'], 3: ['health', 'disease', 'hospital'],
               7: ['energy', 'solar', 'electricity'], 13: ['climate', 'emissions', 'warming']}


def corpus(n_per_sdg=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sdg, words in TOPIC_WORDS.items():
        for i in range(n_per_sdg):
            w = rng.choice(words, 4)
            rows.append({'text_id': f'{sdg}_{i}', 'sdg': sdg, 'agreement': [1.0, 0.6, 0.2, 1 / 3][i % 4],
                         'text': f'the report on {w[0]} and {w[1]} in the region {w[2]} {w[3]}'})
    return pd.DataFrame(rows)


@pytest.fixture(scope='module')
def model():
    df = corpus()
    return tfidf.fit(df['text'], df['sdg'], C=1.0)


def test_predict_top3_returns_three_distinct_sorted_sdgs(model):
    top = tfidf.predict_top3('solar energy and electricity for the region', model=model)
    sdgs, probs = [s for s, _ in top], [p for _, p in top]
    assert len(top) == 3 and len(set(sdgs)) == 3
    assert all(isinstance(s, int) and 1 <= s <= 15 for s in sdgs)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs == sorted(probs, reverse=True)
    assert sdgs[0] == 7  # the energy words should win


def test_predict_proba_has_15_columns_summing_to_one(model):
    p = tfidf.predict_proba_sdg(model, ['climate emissions', 'poor income'])
    assert p.shape == (2, 15) and np.allclose(p.sum(axis=1), 1)
    absent = [k - 1 for k in range(1, 16) if k not in TOPIC_WORDS]
    assert (p[:, absent] == 0).all()  # SDGs never seen in training get probability 0
    assert p[0].argmax() + 1 == 13 and p[1].argmax() + 1 == 1


def test_training_subset_filters_on_agreement():
    df = corpus()
    sizes = {name: len(tfidf.training_subset(df, t)) for name, t in tfidf.THRESHOLDS.items()}
    # agreements cycle 1.0, 0.6, 0.2, 1/3 -> T0 all, T1 drops 0.2, T2 keeps 1.0 and 0.6, T3 keeps 1.0
    assert sizes == {'T0': 32, 'T1': 24, 'T2': 16, 'T3': 8}
    assert len(tfidf.training_subset(pd.DataFrame({'agreement': [0.75, 0.7499]}), 0.75)) == 1


def test_tune_C_picks_a_grid_value_and_reports_each(model):
    df = corpus()
    val = corpus(n_per_sdg=3, seed=1)
    best_C, best_model, rows = tfidf.tune_C(df, val, Cs=[0.3, 3])
    assert best_C in (0.3, 3) and [r['C'] for r in rows] == [0.3, 3]
    assert all(0 <= r['val_macro_f1'] <= 1 for r in rows)
    assert best_model.named_steps['lr'].C == best_C


def test_top_terms_and_save_load_roundtrip(model, tmp_path):
    terms = pd.DataFrame(tfidf.top_terms(model, n=3))
    assert len(terms) == 4 * 3 and set(terms['sdg']) == set(TOPIC_WORDS)
    assert terms.loc[(terms['sdg'] == 3) & (terms['rank'] == 1), 'term'].item() in TOPIC_WORDS[3]
    path = tfidf.save_model(model, tmp_path / 'm.joblib')
    loaded = tfidf.load_model(path)
    assert tfidf.predict_top3('hospital disease', model=loaded) == tfidf.predict_top3('hospital disease', model=model)
