"""Tests for sdg_classifier.data on synthetic data only (no OSDG file, no internet, no models)."""

import numpy as np
import pandas as pd
import pytest

from sdg_classifier.data import (
    agreement_band, assign_splits, build_dataset, construct_labels, drop_duplicate_copies, find_duplicates,
    load_osdg, normalize_text,
)

N_FOLDS = 10  # smaller than the real 20 so tiny synthetic data has enough documents per fold


def make_osdg(n_docs=120, per_doc=4, seed=0):
    """Synthetic OSDG-like frame: every row accepted (pos > neg), unique texts, SDGs 1-15."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_docs):
        for j in range(per_doc):
            neg = int(rng.integers(0, 3))
            pos = neg + int(rng.integers(1, 4))
            rows.append({'doi': f'10.0/doc{d}', 'text_id': f't{d}_{j}', 'text': f'document {d} excerpt {j}',
                         'sdg': int(rng.integers(1, 16)), 'labels_negative': neg, 'labels_positive': pos,
                         'agreement': (pos - neg) / (pos + neg)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- labels

def test_ties_and_rejected_dropped_accepted_keep_sdg():
    df = pd.DataFrame({
        'doi': ['a', 'a', 'b', 'b'], 'text_id': ['acc', 'rej', 'tie', 'acc2'], 'text': ['w', 'x', 'y', 'z'],
        'sdg': [3, 5, 7, 12], 'labels_positive': [3, 1, 2, 1], 'labels_negative': [1, 4, 2, 0],
        'agreement': [0.5, 0.6, 0.0, 1.0],
    })
    kept, report = construct_labels(df)
    assert list(kept['text_id']) == ['acc', 'acc2']
    assert list(kept['sdg']) == [3, 12]
    assert report['overall'] == {'total': 4, 'kept': 2, 'dropped_rejected': 1, 'dropped_tie': 1}
    assert report['per_sdg'][5]['dropped_rejected'] == 1
    assert report['per_sdg'][7]['dropped_tie'] == 1
    assert report['per_sdg'][1] == {'total': 0, 'kept': 0, 'dropped_rejected': 0, 'dropped_tie': 0}


@pytest.mark.parametrize('a, band', [(1.0, 'unanimous'), (0.999, 'clear'), (0.5, 'clear'),
                                     (0.4999, 'narrow'), (0.33, 'narrow'), (0.0, 'narrow')])
def test_agreement_band_boundaries(a, band):
    assert agreement_band(a) == band


def test_load_osdg_tab_separated_and_sdg_filter(tmp_path):
    df = make_osdg(n_docs=2)
    df.loc[0, 'sdg'] = 16  # outside 1-15: dropped
    path = tmp_path / 'osdg.csv'
    df.to_csv(path, sep='\t', index=False)
    loaded = load_osdg(path)
    assert len(loaded) == len(df) - 1 and loaded['sdg'].between(1, 15).all()


# ---------------------------------------------------------------- duplicates

def test_normalize_text():
    assert normalize_text('  Clean   WATER\n for All ') == 'clean water for all'


def test_duplicates_reported_and_one_copy_kept():
    df = make_osdg(n_docs=3, per_doc=2)
    df.loc[2, 'text'] = '  ' + df.loc[0, 'text'].upper() + ' '   # copy of row 0 in another document
    df.loc[2, 'sdg'] = df.loc[0, 'sdg'] % 15 + 1                   # ...with a conflicting SDG
    out, report = find_duplicates(df)
    assert report['n_duplicate_groups'] == 1 and report['n_extra_copies'] == 1
    assert report['n_groups_with_conflicting_sdg'] == 1 and report['n_groups_spanning_documents'] == 1
    assert len(drop_duplicate_copies(out)) == len(df) - 1


def test_duplicate_texts_never_cross_splits():
    df = make_osdg()
    # Plant copies of one text in 6 different documents.
    for d in range(0, 60, 10):
        df.loc[df['text_id'] == f't{d}_0', 'text'] = 'The SAME text   about clean water.'
    kept, _ = construct_labels(df)
    kept, _ = find_duplicates(kept)
    split = assign_splits(kept, n_folds=N_FOLDS)
    norm = kept['text'].map(normalize_text)
    assert split[norm == 'the same text about clean water.'].nunique() == 1
    assert split.groupby(norm).nunique().max() == 1  # every duplicate group within one split

    final, report = build_dataset(df, n_folds=N_FOLDS)
    assert report['duplicates']['accepted_rows']['n_extra_copies'] == 5
    assert final['text'].map(normalize_text).is_unique


# ---------------------------------------------------------------- split

def test_no_document_in_two_splits_and_rough_proportions():
    final, _ = build_dataset(make_osdg(), n_folds=N_FOLDS)
    assert final.groupby('doi')['split'].nunique().max() == 1
    assert set(final['split']) == {'train', 'val', 'test'}
    share = final['split'].value_counts(normalize=True)
    assert share['train'] > share['val'] and share['train'] > share['test']


def test_split_is_reproducible_with_same_seed():
    df = make_osdg()
    a, _ = build_dataset(df, seed=42, n_folds=N_FOLDS)
    b, _ = build_dataset(df, seed=42, n_folds=N_FOLDS)
    c, _ = build_dataset(df, seed=7, n_folds=N_FOLDS)
    pd.testing.assert_series_equal(a.set_index('text_id')['split'], b.set_index('text_id')['split'])
    assert not a.set_index('text_id')['split'].equals(c.set_index('text_id')['split'])
