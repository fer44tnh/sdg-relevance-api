"""Tables for the Part 2 notebook, built ONLY from files in results/part2 (metrics, comparisons, summaries).

No training, no data/ access, no excerpt text: every function reads JSON/CSV results and returns pandas
DataFrames or plain strings. Plots live in plots.py.

Contents:
    FULL_TEST / SUBSET                          - which result files make up each table
    load_json / metrics                         - read a results file
    label_table / split_table / sdg_split_table / band_mix_table   - section 1 (data_summary.json)
    main_table / format_main_table              - section 2 (one row per model)
    comparison_table / describe_difference      - paired-bootstrap differences, in numbers and words
    band_table                                  - macro-F1 per agreement band
    threshold_table / threshold_sentences       - model A's training-threshold experiment
    per_sdg_f1 / confusion_frame / top_confusions / reliability_frame
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results' / 'part2'
SDG_NAMES_PATH = Path(__file__).resolve().parent.parent / 'prompts' / 'sdg_description.json'
SDGS = list(range(1, 16))
BANDS = ['unanimous', 'clear', 'narrow']
SPLITS = ['train', 'val', 'test']

# (letter, label, metrics file stem). The subset rows reuse the full-test model, scored on llm_subset_ids.csv.
FULL_TEST = [('A', 'A: TF-IDF + LR', 'tfidf_T0'),
             ('B', 'B: bge-small + LR', 'embed_bge_small_T0'),
             ('C', 'C: zero-shot bge-small', 'zeroshot_bge_small'),
             ('D', 'D: SetFit N=16', 'setfit_bge_small_N16')]
LLM = ('E', 'E: Llama 3.2 3B (Ollama)', 'llm_llama3_2_3b')
SUBSET_SUFFIX = '_llm300'
SUBSET = [(k, label, stem + SUBSET_SUFFIX) for k, label, stem in FULL_TEST] + [LLM]

COST_NOTE = ('$0 for every model: free open models run locally on CPU, no paid API. '
             'Electricity and hardware are not counted.')


# ---------------------------------------------------------------- reading

def load_json(name, results_dir=RESULTS_DIR):
    return json.loads((Path(results_dir) / name).read_text(encoding='utf-8'))


def metrics(stem, results_dir=RESULTS_DIR):
    return load_json(f'metrics_{stem}.json', results_dir)


def base_stem(stem):
    """'tfidf_T0_llm300' -> 'tfidf_T0': the full-test run of the same model (for timing and size)."""
    return stem[:-len(SUBSET_SUFFIX)] if stem.endswith(SUBSET_SUFFIX) else stem


def sdg_names(path=SDG_NAMES_PATH):
    """{1: 'No Poverty', ...}; falls back to 'SDG k' if the file is missing."""
    try:
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        return {k: d[str(k)]['name'] for k in SDGS}
    except (OSError, KeyError, ValueError):
        return {k: f'SDG {k}' for k in SDGS}


def _ci(block, metric):
    c = block['ci'][metric]
    return c['estimate'], c['ci_low'], c['ci_high']


def fmt_ci(est, lo, hi, digits=3, signed=False):
    if est is None or (isinstance(est, float) and np.isnan(est)):
        return 'n/a'
    f = f'{{:+.{digits}f}}' if signed else f'{{:.{digits}f}}'
    return f'{f.format(est)} [{f.format(lo)}, {f.format(hi)}]'


# ---------------------------------------------------------------- section 1: data

def label_table(summary):
    """Per SDG and overall: raw rows, kept (accepted by the volunteer majority), rejected, ties."""
    lc = summary['label_construction']
    rows = [{'sdg': str(k), **lc['per_sdg'][str(k)]} for k in SDGS] + [{'sdg': 'all', **lc['overall']}]
    df = pd.DataFrame(rows).set_index('sdg')
    df['kept_share'] = df['kept'] / df['total']
    return df[['total', 'kept', 'dropped_rejected', 'dropped_tie', 'kept_share']]


def split_table(summary):
    df = pd.DataFrame(summary['per_split']).T.loc[SPLITS]
    df['share_of_excerpts'] = df['excerpts'] / df['excerpts'].sum()
    return df


def _counts(summary):
    return pd.DataFrame(summary['counts'])


def sdg_split_table(summary):
    """Excerpts per SDG (rows) and split (columns), plus the total."""
    t = _counts(summary).pivot_table(index='sdg', columns='split', values='n', aggfunc='sum', fill_value=0)
    t = t.reindex(index=SDGS, columns=SPLITS, fill_value=0)
    t['total'] = t.sum(axis=1)
    return t


def band_mix_table(summary):
    """Share of excerpts in each agreement band, per split (rows sum to 1), and the counts."""
    t = _counts(summary).pivot_table(index='split', columns='agreement_band', values='n', aggfunc='sum', fill_value=0)
    t = t.reindex(index=SPLITS, columns=BANDS, fill_value=0)
    return t, t.div(t.sum(axis=1), axis=0)


# ---------------------------------------------------------------- section 2: main table

def model_size_mb(stem, results_dir=RESULTS_DIR):
    """Size on disk in MB from the model's metrics file; model A's is in the threshold experiment file."""
    size = metrics(base_stem(stem), results_dir).get('model_size_mb')
    if size is None and base_stem(stem).startswith('tfidf'):
        exp = load_json('tfidf_threshold_experiment.json', results_dir)
        if exp.get('selected_version') == base_stem(stem).split('_')[-1]:
            size = exp.get('saved_model_size_mb')
    return size


def main_table(rows, results_dir=RESULTS_DIR):
    """One row per model: macro-F1, accuracy and top-3 with 95% CIs, ECE, seconds per 1,000 texts, size, cost.
    Timing and size are those of the model's own full-test run (the same model on the subset)."""
    out = []
    for key, label, stem in rows:
        m = metrics(stem, results_dir)
        o, base = m['overall'], metrics(base_stem(stem), results_dir)
        cal = o['calibration']
        row = {'key': key, 'model': label, 'file': f'metrics_{stem}.json', 'n': o['n'],
               'documents': o['ci']['n_documents']}
        for metric in ('macro_f1', 'accuracy', 'top3_accuracy'):
            row[metric], row[f'{metric}_lo'], row[f'{metric}_hi'] = _ci(o, metric)
        row['ece'] = cal['ece'] if cal.get('meaningful') else np.nan
        row['ece_note'] = cal.get('note') or ('' if cal.get('meaningful') else cal.get('reason', ''))
        timing = base.get('timing') or {}
        row['sec_per_1000'] = timing.get('seconds_per_1000_texts', np.nan)
        row['timing_note'] = (f"{timing['n_texts']} texts" + (f"; {timing['note']}" if timing.get('note') else '')
                              if timing else 'not measured')
        size = model_size_mb(stem, results_dir)
        row['size_mb'] = np.nan if size is None else size
        row['cost_usd'] = 0.0
        out.append(row)
    return pd.DataFrame(out)


def format_main_table(df):
    """Display version of main_table: CI strings, ECE flags, rounded time and size."""
    def ece(r):
        if np.isnan(r['ece']):
            return 'n/a (ranks, not probabilities)' if 'rank' in r['ece_note'] else 'n/a'
        return f"{r['ece']:.3f}" + (' (approx.)' if r['ece_note'].startswith('approximate') else '')

    def secs(v):
        return 'not measured' if np.isnan(v) else (f'{v:,.2f}' if v < 10 else f'{v:,.0f}')

    return pd.DataFrame({
        'Model': df['model'],
        'Macro-F1 [95% CI]': [fmt_ci(*r) for r in df[['macro_f1', 'macro_f1_lo', 'macro_f1_hi']].to_numpy()],
        'Accuracy [95% CI]': [fmt_ci(*r) for r in df[['accuracy', 'accuracy_lo', 'accuracy_hi']].to_numpy()],
        'Top-3 accuracy [95% CI]': [fmt_ci(*r) for r in df[['top3_accuracy', 'top3_accuracy_lo', 'top3_accuracy_hi']].to_numpy()],
        'ECE': [ece(r) for _, r in df.iterrows()],
        'Seconds per 1,000 texts': [secs(v) for v in df['sec_per_1000']],
        'Size on disk (MB)': ['n/a' if np.isnan(v) else f'{v:,.0f}' for v in df['size_mb']],
        'Cost (USD)': [f'${v:.0f}' for v in df['cost_usd']],
    }).set_index('Model')


# ---------------------------------------------------------------- paired comparisons

def describe_difference(a, b, d, metric='macro-F1', digits=3):
    """One sentence on a paired-bootstrap difference a - b with its 95% CI."""
    est, lo, hi = d['estimate'], d['ci_low'], d['ci_high']
    ci = fmt_ci(est, lo, hi, digits, signed=True)
    if lo > 0:
        verdict = f'{a} is higher; the CI excludes 0'
    elif hi < 0:
        verdict = f'{a} is lower; the CI excludes 0'
    else:
        verdict = 'the CI includes 0, so no reliable difference'
    return f'{a} - {b}, {metric}: {ci}: {verdict}.'


def comparison_table(pairs, results_dir=RESULTS_DIR, labels=None):
    """pairs: [(stem_a, stem_b)] with a compare_<a>_vs_<b>.json file. One row per pair and metric."""
    labels = labels or {}
    rows = []
    for a, b in pairs:
        c = load_json(f'compare_{a}_vs_{b}.json', results_dir)['overall']
        for metric, name in (('macro_f1', 'macro-F1'), ('accuracy', 'accuracy'), ('top3_accuracy', 'top-3')):
            d = c[metric]
            rows.append({'A': labels.get(a, a), 'B': labels.get(b, b), 'metric': name,
                         'A - B [95% CI]': fmt_ci(d['estimate'], d['ci_low'], d['ci_high'], signed=True),
                         'CI excludes 0': bool(d['ci_low'] > 0 or d['ci_high'] < 0),
                         'share of resamples A > B': d['share_resamples_a_better']})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- agreement bands

def band_table(rows, results_dir=RESULTS_DIR):
    """Long table: model, band, n, macro-F1 with its 95% CI."""
    out = []
    for key, label, stem in rows:
        for band, blk in metrics(stem, results_dir)['by_agreement_band'].items():
            est, lo, hi = _ci(blk, 'macro_f1')
            out.append({'key': key, 'model': label, 'band': band, 'n': blk['n'],
                        'macro_f1': est, 'macro_f1_lo': lo, 'macro_f1_hi': hi})
    df = pd.DataFrame(out)
    df['band'] = pd.Categorical(df['band'], BANDS, ordered=True)
    return df.sort_values(['key', 'band']).reset_index(drop=True)


# ---------------------------------------------------------------- threshold experiment (model A)

def threshold_table(exp):
    rows = []
    for v, d in exp['versions'].items():
        t = d['test']
        row = {'version': v, 'agreement threshold': d['threshold'], 'training excerpts': d['n_train'], 'C': d['C'],
               'val macro-F1': d['val_macro_f1'],
               'test macro-F1 [95% CI]': fmt_ci(t['macro_f1']['estimate'], t['macro_f1']['ci_low'], t['macro_f1']['ci_high']),
               'test ECE': d['test_ece']}
        for band in BANDS:
            b = d['test_macro_f1_by_band'][band]
            row[f'test macro-F1, {band}'] = fmt_ci(b['estimate'], b['ci_low'], b['ci_high'])
        rows.append(row)
    return pd.DataFrame(rows).set_index('version')


def threshold_sentences(exp):
    """Overall paired differences in words, plus a count of the band-level ones whose CI excludes 0."""
    lines, n_bands, n_excl = [], 0, 0
    for pair, d in exp['paired_macro_f1_differences'].items():
        a, b = pair.split('_vs_')
        lines.append(describe_difference(a, b, d['overall']))
        for band in BANDS:
            n_bands += 1
            n_excl += d[band]['ci_low'] > 0 or d[band]['ci_high'] < 0
    lines.append(f'Per agreement band: {n_excl} of {n_bands} paired differences have a 95% CI that excludes 0.')
    return lines


# ---------------------------------------------------------------- per SDG, confusion, reliability

def per_sdg_f1(rows, results_dir=RESULTS_DIR):
    """Models (rows) x SDG 1-15 (columns) test F1."""
    data = {label: {k: metrics(stem, results_dir)['overall']['per_sdg'][str(k)]['f1'] for k in SDGS}
            for _, label, stem in rows}
    return pd.DataFrame(data).T[SDGS]


def confusion_frame(stem, results_dir=RESULTS_DIR):
    """True SDG (rows) x predicted SDG (columns) counts; a 'no answer' column is added if the model had any."""
    cm = metrics(stem, results_dir)['overall']['confusion_matrix']
    df = pd.DataFrame(cm['matrix'], index=SDGS, columns=SDGS)
    if 'no_answer' in cm:
        df['no answer'] = cm['no_answer']
    df.index.name, df.columns.name = 'true SDG', 'predicted SDG'
    return df


def top_confusions(cm, k=10, names=None):
    """The k largest off-diagonal cells: true SDG, predicted SDG, count and share of the true SDG's excerpts."""
    names = names or {}
    support = cm.sum(axis=1)
    rows = [{'true SDG': t, 'predicted SDG': p, 'count': int(cm.loc[t, p]), 'share of true SDG': cm.loc[t, p] / support[t]}
            for t in cm.index for p in cm.columns if p != t and cm.loc[t, p] > 0]
    df = pd.DataFrame(rows, columns=['true SDG', 'predicted SDG', 'count', 'share of true SDG'])
    df = df.sort_values(['count', 'true SDG'], ascending=[False, True]).head(k).reset_index(drop=True)
    if names:
        df.insert(1, 'true name', df['true SDG'].map(names))
        df.insert(3, 'predicted name', df['predicted SDG'].map(lambda s: names.get(s, s)))
    return df


def reliability_frame(stem, results_dir=RESULTS_DIR):
    """The reliability-diagram table (10 bins) for one model, or None if calibration is not meaningful."""
    cal = metrics(stem, results_dir)['overall']['calibration']
    if not cal.get('meaningful'):
        return None
    df = pd.DataFrame(cal['reliability'])
    df['share_of_texts'] = df['n'] / df['n'].sum()
    return df
