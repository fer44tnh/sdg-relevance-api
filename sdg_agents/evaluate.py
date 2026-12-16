"""Run the agentic judge on the Part 1 sample and compare it with the human annotators.

Uses the SAME excerpts as Part 1 (results/judge_sample_200.csv), so results compare directly with the
single GPT-4.1 judge. `n` takes the first n excerpts of that sample, for a cheap pilot.

Outputs in results/discussion/ (prefix = run tag):
  <tag>_predictions.csv     one row per excerpt: final label, how it was decided, who gave way, cost
  <tag>_transcripts.jsonl   every turn (labels and justifications). Git-ignored by default: justifications
                            can quote the excerpts, which are not redistributed in this repo.
  <tag>_metrics.json        accuracy, kappa, by agreement band, decision paths, cost
"""

import json
from pathlib import Path

import pandas as pd

from .discussion import NoValidTurnError, discuss

RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results'
SAMPLE_FILE = RESULTS_DIR / 'judge_sample_200.csv'
OUT_DIR = RESULTS_DIR / 'discussion'


def load_sample(data_path, n=None, sample_file=SAMPLE_FILE):
    """The Part 1 sample (ids, human votes) joined with the excerpt texts from the local OSDG file."""
    sample = pd.read_csv(sample_file)
    if n:
        sample = sample.head(n)
    texts = pd.read_csv(data_path, sep=None, engine='python', usecols=['text_id', 'text'])
    out = sample.merge(texts, on='text_id', how='left')
    missing = int(out['text'].isna().sum())
    if missing:
        raise ValueError(f'{missing} sample excerpts are not in {data_path}; is it the 2021-09-30 OSDG release?')
    return out


def run(sample, agents, out_dir, tag, max_cost=1.0, max_rounds=2, log=print):
    """Discuss every excerpt not already done. Each result is appended at once, so a crash or Ctrl+C loses
    nothing and a rerun continues where it stopped. Stops before starting an excerpt once `max_cost` is spent."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path, trans_path = out_dir / f'{tag}_predictions.csv', out_dir / f'{tag}_transcripts.jsonl'
    done = pd.read_csv(preds_path) if preds_path.exists() else pd.DataFrame(columns=['text_id', 'cost_usd'])
    spent = float(done['cost_usd'].fillna(0).sum())
    todo = sample[~sample['text_id'].isin(set(done['text_id']))]
    log(f'{len(done)} already done, {len(todo)} to go, ${spent:.4f} spent so far')

    for i, row in enumerate(todo.itertuples(), 1):
        if spent >= max_cost:
            log(f'Budget cap of ${max_cost} reached; stopping. Rerun with a higher --max-cost to continue.')
            break
        rec = {'text_id': row.text_id, 'sdg': row.sdg, 'label': None, 'error': ''}
        try:
            r = discuss(row.text, int(row.sdg), agents['A'], agents['B'], agents['adjudicator'],
                        max_rounds=max_rounds)
            rec.update(label=r['label'], decided_by=r['decided_by'], rounds_used=r['rounds_used'],
                       a_initial=r['initial_labels']['A'], b_initial=r['initial_labels']['B'],
                       a_final=r['final_labels']['A'], b_final=r['final_labels']['B'],
                       gave_way=r['gave_way'], n_api_calls=r['n_api_calls'], cost_usd=r['cost_usd'])
            with open(trans_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'text_id': row.text_id, 'sdg': int(row.sdg), **r}, ensure_ascii=False) + '\n')
        except NoValidTurnError as exc:
            rec.update(error=str(exc), n_api_calls=exc.n_api_calls, cost_usd=exc.cost_usd)
        if rec['cost_usd'] is None:
            raise RuntimeError('a model has no price in sdg_agents/llm.py PRICES_PER_1M, so the budget cap '
                               'cannot work; add its price (or pass --price) and rerun')
        spent += rec['cost_usd']
        pd.DataFrame([rec]).to_csv(preds_path, mode='a', header=not preds_path.exists(), index=False)
        if i % 10 == 0 or i == len(todo):
            log(f'  {len(done) + i}/{len(sample)}  ${spent:.4f}')
    return preds_path


def band(a):
    if a == 1:
        return 'unanimous'
    return 'clear majority (>= 0.5)' if a >= 0.5 else 'split (< 0.5)'


def _scores(y, p):
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    y, p = pd.Series(y).astype(int), pd.Series(p).astype(int)
    acc = (y.values == p.values)
    return {'n': int(len(y)), 'accuracy': round(float(acc.mean()), 3),
            'cohen_kappa': round(float(cohen_kappa_score(y, p)), 3) if len(set(y)) > 1 else None,
            'recall_accepted': round(float(acc[y.values == 1].mean()), 3) if (y == 1).any() else None,
            'recall_rejected': round(float(acc[y.values == 0].mean()), 3) if (y == 0).any() else None,
            'share_relevant': round(float(p.mean()), 3)}


def report(sample, preds, models):
    df = sample.drop(columns=['text'], errors='ignore').merge(preds, on=['text_id', 'sdg'])
    ok = df.dropna(subset=['label']).copy()
    for c in ('label', 'a_initial', 'b_initial', 'rounds_used'):
        ok[c] = ok[c].astype(int)
    ok['band'] = ok['agreement'].apply(band)
    y = ok['human_label']
    agreed0 = ok['a_initial'] == ok['b_initial']
    m = {
        'models': models,
        'n_sampled': len(df), 'n_scored': len(ok), 'n_failed': int(df['label'].isna().sum()),
        'final': _scores(y, ok['label']),
        # each agent's independent round-0 label is a single-judge baseline at no extra cost
        'agent_A_alone': _scores(y, ok['a_initial']),
        'agent_B_alone': _scores(y, ok['b_initial']),
        'initial_agreement_rate': round(float(agreed0.mean()), 3),
        'decided_by': ok['decided_by'].value_counts().to_dict(),
        'rounds_used': ok['rounds_used'].value_counts().sort_index().to_dict(),
        'gave_way_when_they_disagreed': ok.loc[~agreed0, 'gave_way'].value_counts().to_dict(),
        'final_accuracy_by_path': {
            'agreed in round 0': _scores(y[agreed0], ok.loc[agreed0, 'label']) if agreed0.any() else None,
            'converged in discussion': (lambda s: _scores(y[s], ok.loc[s, 'label']) if s.any() else None)(
                ~agreed0 & (ok['decided_by'] == 'agreement')),
            'adjudicated': (lambda s: _scores(y[s], ok.loc[s, 'label']) if s.any() else None)(
                ok['decided_by'] == 'adjudicator'),
        },
        'final_accuracy_by_agreement_band': {
            b: _scores(y[ok['band'] == b], ok.loc[ok['band'] == b, 'label']) for b in sorted(ok['band'].unique())},
        'total_cost_usd': round(float(df['cost_usd'].sum()), 4),
        'cost_per_excerpt_usd': round(float(df['cost_usd'].mean()), 6),
        'api_calls_per_excerpt': round(float(df['n_api_calls'].mean()), 2),
    }
    return m


def print_summary(m):
    f = m['final']
    print(f"\n=== Agentic judge vs human majority ({m['n_scored']} excerpts, {m['n_failed']} failed) ===")
    print(f"Final:      accuracy {f['accuracy']}  kappa {f['cohen_kappa']}  "
          f"accepted {f['recall_accepted']}  rejected {f['recall_rejected']}")
    for k in ('agent_A_alone', 'agent_B_alone'):
        s = m[k]
        print(f"{k:<14}accuracy {s['accuracy']}  kappa {s['cohen_kappa']}")
    print(f"Agreed straight away: {m['initial_agreement_rate']:.0%}   decided by: {m['decided_by']}")
    print(f"Who gave way when they disagreed: {m['gave_way_when_they_disagreed']}")
    print(f"Cost: ${m['total_cost_usd']} total, ${m['cost_per_excerpt_usd']} and "
          f"{m['api_calls_per_excerpt']} calls per excerpt")
