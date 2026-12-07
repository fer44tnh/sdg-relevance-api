"""Data: loading, label construction, duplicate handling and the document-level split.

Pipeline (see build_dataset):
    1. load_osdg          - read the OSDG file (tab- or comma-separated), keep SDGs 1-15
    2. construct_labels   - keep excerpts the human majority accepted; drop rejected and ties
    3. find_duplicates    - group identical texts (after lowercasing and collapsing whitespace)
    4. assign_splits      - 70/15/15 train/val/test by DOCUMENT, stratified by SDG; documents that
                            share a duplicate text are kept together, so copies never cross splits
    5. drop_duplicate_copies - keep one copy per duplicate group

The test set is every accepted excerpt in the test documents, whatever its agreement. Any training
threshold on agreement (a later step) filters the training set only.

Nothing in this module writes excerpt text anywhere.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SDGS = list(range(1, 16))
REQUIRED_COLUMNS = ['doi', 'text_id', 'text', 'sdg', 'labels_negative', 'labels_positive', 'agreement']
BANDS = ['unanimous', 'clear', 'narrow']
SPLITS = ['train', 'val', 'test']

SEED = 42
N_FOLDS = 20
N_VAL_FOLDS = 3
N_TEST_FOLDS = 3


# ---------------------------------------------------------------- 1. load

def load_osdg(path):
    """Read the OSDG CSV. The separator is taken from the header line (tab in the Zenodo release)."""
    with open(path, encoding='utf-8-sig') as f:
        header = f.readline()
    df = pd.read_csv(path, sep='\t' if '\t' in header else ',', encoding='utf-8-sig',
                     dtype={'text_id': str, 'doi': str})
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f'OSDG file is missing columns: {sorted(missing)}')
    if df['text_id'].duplicated().any():
        raise ValueError('text_id is not unique')
    return df[df['sdg'].isin(SDGS)].reset_index(drop=True)


# ---------------------------------------------------------------- 2. labels

def agreement_band(a):
    """unanimous (a == 1), clear (0.5 <= a < 1), narrow (a < 0.5)."""
    if np.isclose(a, 1.0):
        return 'unanimous'
    return 'clear' if a >= 0.5 else 'narrow'


def vote_status(df):
    """'accepted' if more volunteers accepted the SDG than rejected it, 'rejected' if fewer, else 'tie'."""
    pos, neg = df['labels_positive'], df['labels_negative']
    return pd.Series(np.select([pos > neg, pos < neg], ['accepted', 'rejected'], 'tie'), index=df.index)


def construct_labels(df):
    """Keep the accepted excerpts; their `sdg` is the class. Returns (kept, report).

    report: counts of total / accepted (kept) / rejected / ties, overall and per SDG.
    """
    status = vote_status(df)
    counts = pd.crosstab(df['sdg'], status).reindex(index=SDGS, columns=['accepted', 'rejected', 'tie'],
                                                    fill_value=0)
    per_sdg = {int(s): {'total': int(r.sum()), 'kept': int(r['accepted']), 'dropped_rejected': int(r['rejected']),
                        'dropped_tie': int(r['tie'])} for s, r in counts.iterrows()}
    overall = {k: sum(v[k] for v in per_sdg.values()) for k in ('total', 'kept', 'dropped_rejected', 'dropped_tie')}

    kept = df[status == 'accepted'].copy()
    kept['agreement_band'] = kept['agreement'].map(agreement_band)
    return kept.reset_index(drop=True), {'overall': overall, 'per_sdg': per_sdg}


# ---------------------------------------------------------------- 3. duplicates

def normalize_text(text):
    """Lowercase and collapse all whitespace (incl. leading/trailing) to single spaces."""
    return ' '.join(str(text).lower().split())


def find_duplicates(df):
    """Add `dup_group`: rows with the same normalized text share an id (singletons get their own).
    Returns (df, report)."""
    out = df.copy()
    norm = out['text'].map(normalize_text)
    out['dup_group'] = pd.factorize(norm)[0]
    sizes = out.groupby('dup_group')['text_id'].transform('size')
    dups = out[sizes > 1]
    by_group = dups.groupby('dup_group')
    report = {
        'normalization': 'lowercase + collapse whitespace',
        'n_duplicate_groups': int(dups['dup_group'].nunique()),
        'n_rows_in_duplicate_groups': int(len(dups)),
        'n_extra_copies': int(len(dups) - dups['dup_group'].nunique()),
        'n_groups_with_conflicting_sdg': int((by_group['sdg'].nunique() > 1).sum()) if len(dups) else 0,
        'n_groups_spanning_documents': int((by_group['doi'].nunique() > 1).sum()) if len(dups) else 0,
    }
    return out, report


def drop_duplicate_copies(df):
    """Keep one row per dup_group: highest agreement, then most votes, then smallest text_id."""
    order = df.assign(_votes=df['labels_positive'] + df['labels_negative']).sort_values(
        ['dup_group', 'agreement', '_votes', 'text_id'], ascending=[True, False, False, True])
    return order.drop_duplicates('dup_group').drop(columns='_votes').sort_index()


# ---------------------------------------------------------------- 4. split

def split_groups(df):
    """Grouping key for the split: documents (doi) joined together whenever they share a duplicate
    text, so every copy of a text lands in the same split. Union-find over doi."""
    parent = {d: d for d in df['doi'].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for dois in df.groupby('dup_group')['doi'].unique():
        root = find(dois[0])
        for d in dois[1:]:
            parent[find(d)] = root
    return df['doi'].map(find)


def assign_splits(df, seed=SEED, n_folds=N_FOLDS, n_val=N_VAL_FOLDS, n_test=N_TEST_FOLDS):
    """Return a Series of 'train' / 'val' / 'test', one per row.

    StratifiedGroupKFold cuts the rows into n_folds folds with no group in two folds, keeping the SDG
    mix of each fold close to the overall mix. Folds 0..n_test-1 -> test, the next n_val -> val,
    the rest -> train (20 folds -> 14/3/3 = 70/15/15).
    """
    groups = split_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for i, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), df['sdg'], groups)):
        fold[idx] = i
    split = np.where(fold < n_test, 'test', np.where(fold < n_test + n_val, 'val', 'train'))
    return pd.Series(split, index=df.index, name='split')


# ---------------------------------------------------------------- pipeline

def build_dataset(df, seed=SEED, n_folds=N_FOLDS):
    """Raw OSDG rows -> (kept rows with `split` and `agreement_band`, one per duplicate group; report)."""
    _, dup_all = find_duplicates(df)  # reported on all rows, before dropping rejected/ties
    kept, label_report = construct_labels(df)
    kept, dup_kept = find_duplicates(kept)
    kept['split'] = assign_splits(kept, seed=seed, n_folds=n_folds)
    final = drop_duplicate_copies(kept).reset_index(drop=True)
    report = {'label_construction': label_report,
              'duplicates': {'all_rows': dup_all, 'accepted_rows': dup_kept}}
    return final, report


def load_split(osdg_path, split, splits_dir='splits'):
    """Rows of one split, in the order of splits/<split>_ids.csv, with the columns models and
    evaluation need: text_id, doi, text, sdg, agreement, agreement_band."""
    ids = pd.read_csv(Path(splits_dir) / f'{split}_ids.csv', dtype={'text_id': str})['text_id']
    df = load_osdg(osdg_path).set_index('text_id')
    missing = set(ids) - set(df.index)
    if missing:
        raise ValueError(f'{len(missing)} {split} ids not in {osdg_path}: is this the file the splits were built from?')
    out = df.loc[ids].reset_index()
    if (out['labels_positive'] <= out['labels_negative']).any():
        raise ValueError(f'{split} split contains excerpts that were not accepted by the human majority')
    out['agreement_band'] = out['agreement'].map(agreement_band)
    return out[['text_id', 'doi', 'text', 'sdg', 'agreement', 'agreement_band']]


def summarize(final):
    """Counts per split x SDG x agreement_band (long format), plus documents/excerpts per split."""
    counts = (final.groupby(['split', 'sdg', 'agreement_band']).size()
              .rename('n').reset_index())
    per_split = {s: {'excerpts': int((final['split'] == s).sum()),
                     'documents': int(final.loc[final['split'] == s, 'doi'].nunique())} for s in SPLITS}
    return {'per_split': per_split,
            'counts': [{'split': r.split, 'sdg': int(r.sdg), 'agreement_band': r.agreement_band, 'n': int(r.n)}
                       for r in counts.itertuples()]}
