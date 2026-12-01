"""Evaluate the LLM judge against the OSDG human annotators.

Three stages, all run by one command:
  1. sample  - pick N excerpts, balanced across SDGs and across human decisions (accepted / rejected)
  2. run     - call classify() on each one, saving every answer immediately (safe to stop and resume)
  3. report  - compare the LLM labels with the human majority and write the metrics

Usage (from the repo root):
    python scripts/evaluate_judge.py --data data/osdg-community-data.csv --n 200

Your OSDG file stays in data/ (ignored by git). Results go to results/ and contain
text IDs and labels only, not the excerpt texts.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make sdg_api importable

from sdg_api.config import MODEL, PROMPT_FILE, VALID_SDGS  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results'
SEED = 42


# ---------------------------------------------------------------- 1. data and sample

def load_osdg(path):
    """Read the OSDG CSV (tab- or comma-separated) and add the human majority label.

    human_label = 1 if more volunteers accepted the SDG than rejected it, 0 if fewer.
    Ties are dropped: there is no majority to compare with.
    """
    df = pd.read_csv(path, sep=None, engine='python')
    needed = {'text_id', 'text', 'sdg', 'labels_positive', 'labels_negative', 'agreement'}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f'OSDG file is missing columns: {sorted(missing)}')
    df = df[df['sdg'].isin(VALID_SDGS)].copy()
    df = df[df['labels_positive'] != df['labels_negative']]
    df['human_label'] = (df['labels_positive'] > df['labels_negative']).astype(int)
    return df


def balanced_sample(df, n, seed=SEED):
    """About n / (2 x number of SDGs) excerpts per SDG and human decision.

    Balanced on purpose: most OSDG excerpts were accepted, so a random sample would contain
    few rejected ones and say little about whether the LLM can reject a wrong label.
    If a cell has too few excerpts, the shortfall is filled at random from the rest.
    """
    cells = df.groupby(['sdg', 'human_label'])
    per_cell = max(1, n // (len(VALID_SDGS) * 2))
    picked = cells.apply(lambda g: g.sample(min(len(g), per_cell), random_state=seed), include_groups=False)
    picked = df.loc[picked.index.get_level_values(-1)]
    if len(picked) < n:
        rest = df.drop(picked.index)
        picked = pd.concat([picked, rest.sample(n - len(picked), random_state=seed)])
    return picked.sample(frac=1, random_state=seed).head(n)  # shuffle


# ---------------------------------------------------------------- 2. run the judge

def run_judge(sample, out_path, max_cost=1.0, client=None):
    """Call classify() for every excerpt not already in out_path. Each answer is appended
    straight away, so a crash or Ctrl+C loses nothing and a rerun continues where it stopped."""
    from sdg_api.judge import NoValidLabelError, classify

    done = set(pd.read_csv(out_path)['text_id']) if out_path.exists() else set()
    spent = pd.read_csv(out_path)['cost_usd'].sum() if out_path.exists() else 0.0
    todo = sample[~sample['text_id'].isin(done)]
    print(f'{len(done)} already done, {len(todo)} to go, ${spent:.4f} spent so far')

    for i, row in enumerate(todo.itertuples(), 1):
        if spent >= max_cost:
            print(f'Budget cap of ${max_cost} reached; stopping. Rerun with a higher --max-cost to continue.')
            break
        record = {'text_id': row.text_id, 'sdg': row.sdg, 'llm_label': None, 'error': ''}
        try:
            r = classify(row.text, int(row.sdg), client=client)
            record.update(llm_label=r['label'], n_api_calls=r['n_api_calls'], cost_usd=r['cost_usd'], **r['usage'])
        except NoValidLabelError as exc:
            record.update(error=str(exc), n_api_calls=exc.n_api_calls, cost_usd=exc.cost_usd, **exc.usage)
        spent += record['cost_usd']
        pd.DataFrame([record]).to_csv(out_path, mode='a', header=not out_path.exists(), index=False)
        if i % 20 == 0 or i == len(todo):
            print(f'  {len(done) + i}/{len(sample)}  ${spent:.4f}')


# ---------------------------------------------------------------- 3. compare with humans

def agreement_band(a):
    if a == 1:
        return 'unanimous'
    return 'clear majority (>= 0.5)' if a >= 0.5 else 'split (< 0.5)'


def report(sample, preds):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

    df = sample.merge(preds, on=['text_id', 'sdg'])
    failed = int(df['llm_label'].isna().sum())
    ok = df.dropna(subset=['llm_label']).copy()
    ok['llm_label'] = ok['llm_label'].astype(int)
    y, p = ok['human_label'], ok['llm_label']
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()

    ok['band'] = ok['agreement'].apply(agreement_band)
    by_band = (ok.assign(match=(y == p)).groupby('band')
               .agg(n=('match', 'size'), accuracy=('match', 'mean')).round(3).reset_index())
    by_sdg = (ok.assign(match=(y == p)).groupby('sdg')
              .agg(n=('match', 'size'), accuracy=('match', 'mean')).round(3).reset_index())

    metrics = {
        'model': MODEL, 'prompt': PROMPT_FILE, 'seed': SEED,
        'n_sampled': len(df), 'n_scored': len(ok), 'n_failed': failed,
        'accuracy': round(accuracy_score(y, p), 3),
        'cohen_kappa': round(cohen_kappa_score(y, p), 3),
        'recall_accepted': round(tp / (tp + fn), 3) if tp + fn else None,   # humans said relevant: did the LLM agree?
        'recall_rejected': round(tn / (tn + fp), 3) if tn + fp else None,   # humans said not relevant: did the LLM agree?
        'confusion': {'human1_llm1': int(tp), 'human1_llm0': int(fn), 'human0_llm1': int(fp), 'human0_llm0': int(tn)},
        'total_cost_usd': round(float(df['cost_usd'].sum()), 4),
        'cost_per_excerpt_usd': round(float(df['cost_usd'].mean()), 6),
        'by_agreement': by_band.to_dict('records'),
        'by_sdg': by_sdg.to_dict('records'),
    }
    return metrics


def print_summary(m):
    print('\n=== LLM judge vs human majority ===')
    print(f"{m['n_scored']} excerpts scored ({m['n_failed']} failed), model {m['model']}")
    print(f"Accuracy {m['accuracy']}   Cohen's kappa {m['cohen_kappa']}")
    print(f"Agrees when humans accepted: {m['recall_accepted']}   when humans rejected: {m['recall_rejected']}")
    print(f"Cost: ${m['total_cost_usd']} total, ${m['cost_per_excerpt_usd']} per excerpt")
    print('\nBy human agreement:')
    for r in m['by_agreement']:
        print(f"  {r['band']:<24} n={r['n']:<4} accuracy={r['accuracy']}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='path to the OSDG CSV')
    ap.add_argument('--n', type=int, default=200, help='number of excerpts (default 200)')
    ap.add_argument('--max-cost', type=float, default=1.0, help='stop when this many USD are spent (default 1.0)')
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    sample_path = RESULTS_DIR / f'judge_sample_{args.n}.csv'
    preds_path = RESULTS_DIR / f'judge_predictions_{args.n}.csv'

    df = load_osdg(args.data)
    if sample_path.exists():  # reuse the same sample on reruns
        ids = pd.read_csv(sample_path)['text_id']
        sample = df.set_index('text_id').loc[ids].reset_index()
    else:
        sample = balanced_sample(df, args.n)
        sample[['text_id', 'sdg', 'labels_positive', 'labels_negative', 'agreement', 'human_label']].to_csv(
            sample_path, index=False)
    print(f'Sample: {len(sample)} excerpts, {sample["human_label"].mean():.0%} accepted by humans')

    run_judge(sample, preds_path, max_cost=args.max_cost)

    metrics = report(sample, pd.read_csv(preds_path))
    (RESULTS_DIR / f'judge_metrics_{args.n}.json').write_text(json.dumps(metrics, indent=2))
    print_summary(metrics)


if __name__ == '__main__':
    main()
