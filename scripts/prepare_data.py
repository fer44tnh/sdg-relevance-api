"""Prepare the Part 2 dataset: labels, duplicate handling and the document-level split.

Usage (from the repo root):
    python scripts/prepare_data.py --data data/osdg-community-dataset-v21-09-30.csv

Writes (IDs and counts only, never excerpt text):
    splits/train_ids.csv, splits/val_ids.csv, splits/test_ids.csv   - one column: text_id
    results/part2/data_summary.json                                  - counts per split x SDG x agreement_band
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # make sdg_classifier importable

from sdg_classifier.data import (  # noqa: E402
    BANDS, N_FOLDS, N_TEST_FOLDS, N_VAL_FOLDS, SDGS, SEED, SPLITS, build_dataset, load_osdg, summarize,
)

SMALL_TEST_CLASS = 50


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='path to the OSDG CSV')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--splits-dir', default=str(REPO_ROOT / 'splits'))
    ap.add_argument('--summary', default=str(REPO_ROOT / 'results' / 'part2' / 'data_summary.json'))
    args = ap.parse_args()

    raw = load_osdg(args.data)
    final, report = build_dataset(raw, seed=args.seed)

    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        final.loc[final['split'] == s, ['text_id']].sort_values('text_id').to_csv(
            splits_dir / f'{s}_ids.csv', index=False)

    summary = {
        'source': {'file': Path(args.data).name, 'sha256': sha256(args.data), 'rows_sdg_1_15': len(raw),
                   'documents': int(raw['doi'].nunique())},
        'split_config': {'method': 'StratifiedGroupKFold by document (doi), stratified by sdg',
                         'seed': args.seed, 'n_folds': N_FOLDS, 'test_folds': N_TEST_FOLDS, 'val_folds': N_VAL_FOLDS},
        **report,
        'final_rows': len(final),
        **summarize(final),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    print_report(raw, final, summary)
    print(f'\nWrote {splits_dir}\\{{train,val,test}}_ids.csv and {summary_path}')


def print_report(raw, final, summary):
    lc = summary['label_construction']
    o = lc['overall']
    print(f"Source: {summary['source']['file']}  ({o['total']} rows, {summary['source']['documents']} documents)")
    print(f"\n=== Label construction ===\nkept (accepted) {o['kept']}  | dropped rejected {o['dropped_rejected']}"
          f"  | dropped ties {o['dropped_tie']}")
    per = pd.DataFrame(lc['per_sdg']).T.rename_axis('sdg')
    per['kept_%'] = (100 * per['kept'] / per['total']).round(1)
    print(per.to_string())

    print('\n=== Duplicates (lowercase + collapsed whitespace) ===')
    for scope, d in summary['duplicates'].items():
        print(f"{scope:<14} groups={d['n_duplicate_groups']}  rows in groups={d['n_rows_in_duplicate_groups']}  "
              f"extra copies={d['n_extra_copies']}  conflicting SDG={d['n_groups_with_conflicting_sdg']}  "
              f"spanning documents={d['n_groups_spanning_documents']}")
    print(f"final rows after keeping one copy per group: {summary['final_rows']}")

    print('\n=== Split sizes ===')
    for s in SPLITS:
        ps = summary['per_split'][s]
        print(f"{s:<6} excerpts={ps['excerpts']:>6} ({ps['excerpts'] / len(final):.1%})  documents={ps['documents']:>5}")

    counts = pd.crosstab(final['sdg'], final['split']).reindex(index=SDGS, columns=SPLITS, fill_value=0)
    shares = (100 * counts.div(counts.sum(axis=1), axis=0)).round(1).add_suffix('_%')
    print('\n=== Class counts per split ===')
    print(pd.concat([counts, shares], axis=1).to_string())

    test = counts['test'].sort_values()
    print('\n=== Smallest classes in the test set ===')
    print(test.head(5).to_string())
    small = test[test < SMALL_TEST_CLASS]
    print(f'FLAG: SDGs with < {SMALL_TEST_CLASS} test excerpts: {list(map(int, small.index)) or "none"}')

    print('\n=== Agreement-band mix per split (% of split) ===')
    bands = pd.crosstab(final['split'], final['agreement_band'], normalize='index').reindex(
        index=SPLITS, columns=BANDS).mul(100).round(1)
    bands['n'] = final['split'].value_counts().reindex(SPLITS)
    print(bands.to_string())


if __name__ == '__main__':
    main()
