"""Single CLI entry point for Part 2 classifiers.

Usage (from the repo root):
    python scripts/run_classifier.py --model tfidf
    python scripts/run_classifier.py --model embed [--encoder bge_small|minilm] [--thresholds T0 ...]

Trains (where applicable) and evaluates the chosen model, and writes predictions and metrics to
results/part2/ (IDs, labels, probabilities and metrics only, never excerpt text). Trained models go to
models/ (gitignored).

--model tfidf runs the training-threshold experiment for model A:
    for each version T0..T3 (training rows with agreement >= 0 / 0.33 / 0.5 / 0.75; val and test unchanged)
        tune C on val by macro-F1 -> keep the train-only fit with the best C -> predict test once
    then: metrics_tfidf_<T>.json, preds_tfidf_<T>.csv, paired comparisons between every pair of versions,
    tfidf_tuning.csv, tfidf_threshold_experiment.json; the version with the best VAL macro-F1 is saved to
    models/tfidf_lr.joblib and its top-20 terms per SDG go to tfidf_top_terms.csv.
"""

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sdg_classifier import evaluate as ev  # noqa: E402
from sdg_classifier.data import SDGS, load_split  # noqa: E402

DEFAULT_DATA = REPO / 'data' / 'osdg-community-dataset-v21-09-30.csv'


def run_tfidf(data, splits_dir, out_dir, n_boot):
    from sdg_classifier.models import tfidf

    t_start = time.perf_counter()
    train_all, val, test = (load_split(data, s, splits_dir) for s in ('train', 'val', 'test'))
    print(f'train {len(train_all)} | val {len(val)} | test {len(test)}')

    tuning_rows, versions, models = [], {}, {}
    for name, threshold in tfidf.THRESHOLDS.items():
        train = tfidf.training_subset(train_all, threshold)
        t0 = time.perf_counter()
        best_C, model, rows = tfidf.tune_C(train, val)
        print(f'{name} (agreement >= {threshold}): n_train={len(train)}  tuned in {time.perf_counter() - t0:.0f}s  '
              + '  '.join(f"C={r['C']}: val F1 {r['val_macro_f1']:.4f}" for r in rows) + f'  -> C={best_C}')
        for r in rows:
            tuning_rows.append({'version': name, 'threshold': threshold, 'n_train': len(train), **r,
                                'selected': r['C'] == best_C})

        scores = tfidf.predict_proba_sdg(model, test['text'])
        preds = ev.load_predictions(ev.save_predictions(f'tfidf_{name}', test['text_id'], scores, out_dir))
        timing = ev.time_inference(lambda texts: tfidf.predict_proba_sdg(model, texts), list(test['text']))
        best_row = next(r for r in rows if r['C'] == best_C)
        notes = {'threshold': threshold, 'n_train': len(train),
                 'n_train_per_sdg': {str(k): int(v) for k, v in train['sdg'].value_counts().reindex(SDGS, fill_value=0).items()},
                 'C': best_C, 'val_macro_f1': best_row['val_macro_f1'], 'n_features': best_row['n_features'],
                 'fit_seconds': best_row['fit_seconds']}
        metrics = ev.write_metrics(f'tfidf_{name}', test, preds, is_probability=True, timing=timing, notes=notes,
                                   n_boot=n_boot, out_dir=out_dir)
        versions[name] = {'preds': preds, 'metrics': metrics, 'notes': notes}
        models[name] = model

    pd.DataFrame(tuning_rows).to_csv(Path(out_dir) / 'tfidf_tuning.csv', index=False)

    comparisons = {}
    for a, b in combinations(tfidf.THRESHOLDS, 2):
        c = ev.write_comparison(f'tfidf_{a}', f'tfidf_{b}', test, versions[a]['preds'], versions[b]['preds'],
                                n_boot=n_boot, out_dir=out_dir)
        comparisons[f'{a}_vs_{b}'] = c

    # best version chosen on VALIDATION macro-F1 (never on test)
    best = max(versions, key=lambda v: versions[v]['notes']['val_macro_f1'])
    path = tfidf.save_model(models[best])
    size_mb = ev.model_size_mb(path)
    pd.DataFrame(tfidf.top_terms(models[best], 20)).to_csv(Path(out_dir) / 'tfidf_top_terms.csv', index=False)

    summary = {
        'model': 'tfidf_lr', 'selected_version': best, 'selection': 'highest validation macro-F1',
        'saved_model': 'models/tfidf_lr.joblib (gitignored)', 'saved_model_size_mb': size_mb,
        'n_boot': n_boot, 'total_seconds': time.perf_counter() - t_start,
        'versions': {v: {**{k: d['notes'][k] for k in ('threshold', 'n_train', 'C', 'val_macro_f1', 'n_features')},
                         'test': {m: d['metrics']['overall']['ci'][m] for m in ('macro_f1', 'accuracy', 'top3_accuracy')},
                         'test_ece': d['metrics']['overall']['calibration']['ece'],
                         'test_macro_f1_by_band': {b: d['metrics']['by_agreement_band'][b]['ci']['macro_f1']
                                                   for b in d['metrics']['by_agreement_band']},
                         'seconds_per_1000_texts': d['metrics']['timing']['seconds_per_1000_texts']}
                     for v, d in versions.items()},
        'paired_macro_f1_differences': {
            k: {'overall': c['overall']['macro_f1'],
                **{b: c['by_agreement_band'][b]['macro_f1'] for b in c['by_agreement_band']}}
            for k, c in comparisons.items()},
    }
    (Path(out_dir) / 'tfidf_threshold_experiment.json').write_text(json.dumps(summary, indent=2))
    print_summary(summary)


def run_embed(data, splits_dir, out_dir, n_boot, encoder_name, thresholds, timing_n=1000):
    """Model B: cached sentence embeddings + logistic regression, C tuned on val, one fit per threshold."""
    import numpy as np

    from sdg_classifier.models import embeddings as emb
    from sdg_classifier.models.tfidf import THRESHOLDS, training_subset

    t_start = time.perf_counter()
    splits = {s: load_split(data, s, splits_dir) for s in ('train', 'val', 'test')}
    encoder = emb.load_encoder(encoder_name)
    vecs = {}
    for s, df in splits.items():
        t0 = time.perf_counter()
        vecs[s] = emb.embed_cached(encoder_name, df['text_id'], df['text'], encoder=encoder, show_progress_bar=True)
        print(f'{s}: {len(df)} vectors ready in {time.perf_counter() - t0:.0f}s')
    train_all, val, test = splits['train'], splits['val'], splits['test']

    # inference cost for NEW text (encode + classify, no cache) on a fixed random sample of test texts
    rng = np.random.default_rng(ev.SEED)
    timing_texts = test['text'].iloc[rng.choice(len(test), min(timing_n, len(test)), replace=False)].tolist()

    tuning_rows, summary_versions = [], {}
    tfidf_preds = ev.load_predictions(Path(out_dir) / 'preds_tfidf_T0.csv')
    for t in thresholds:
        keep = np.flatnonzero(train_all.index.isin(training_subset(train_all, THRESHOLDS[t]).index))  # row positions
        best_C, clf, rows = emb.tune_C(vecs['train'][keep], train_all['sdg'].to_numpy()[keep], vecs['val'], val['sdg'])
        print(f'{t}: n_train={len(keep)}  ' + '  '.join(f"C={r['C']}: val F1 {r['val_macro_f1']:.4f}" for r in rows)
              + f'  -> C={best_C}')
        tuning_rows += [{'version': t, 'n_train': len(keep), **r, 'selected': r['C'] == best_C} for r in rows]

        name = f'embed_{encoder_name}_{t}'
        preds = ev.load_predictions(ev.save_predictions(name, test['text_id'], emb.predict_proba_sdg(clf, vecs['test']),
                                                        out_dir))
        path = emb.save_model(clf, encoder_name, emb.model_path(encoder_name, t))
        timing = ev.time_inference(lambda x: emb.predict_proba_texts(x, encoder, clf), timing_texts)
        timing['note'] = f'encode (batch {emb.BATCH_SIZE}) + classify, {len(timing_texts)} random test texts, no cache'
        size = {'encoder_mb': emb.encoder_size_mb(encoder_name), 'classifier_mb': ev.model_size_mb(path)}
        size['total_mb'] = size['encoder_mb'] + size['classifier_mb']
        best_row = next(r for r in rows if r['C'] == best_C)
        notes = {'encoder': emb.ENCODERS[encoder_name], 'max_seq_length': emb.MAX_SEQ_LENGTH, 'threshold': THRESHOLDS[t],
                 'n_train': len(keep), 'C': best_C, 'val_macro_f1': best_row['val_macro_f1'], 'size_breakdown_mb': size}
        m = ev.write_metrics(name, test, preds, is_probability=True, timing=timing, size_mb=size['total_mb'],
                             notes=notes, n_boot=n_boot, out_dir=out_dir)
        c = ev.write_comparison(name, 'tfidf_T0', test, preds, tfidf_preds, n_boot=n_boot, out_dir=out_dir)
        summary_versions[t] = {
            'name': name, 'n_train': len(keep), 'C': best_C, 'val_macro_f1': best_row['val_macro_f1'],
            'test': {k: m['overall']['ci'][k] for k in ('macro_f1', 'accuracy', 'top3_accuracy')},
            'test_ece': m['overall']['calibration']['ece'],
            'test_macro_f1_by_band': {b: d['ci']['macro_f1'] for b, d in m['by_agreement_band'].items()},
            'per_sdg_f1': {k: v['estimate'] for k, v in m['overall']['ci']['per_sdg_f1'].items()},
            'seconds_per_1000_texts': timing['seconds_per_1000_texts'], 'size_mb': size,
            'vs_tfidf_T0': {'overall': c['overall'], **c['by_agreement_band']}}

    pd.DataFrame(tuning_rows).to_csv(Path(out_dir) / f'embed_{encoder_name}_tuning.csv', index=False)
    summary = {'model': f'embed_{encoder_name}', 'encoder': emb.ENCODERS[encoder_name], 'n_boot': n_boot,
               'total_seconds': time.perf_counter() - t_start, 'versions': summary_versions}
    (Path(out_dir) / f'embed_{encoder_name}_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({t: {k: v[k] for k in ('C', 'val_macro_f1', 'test', 'test_ece', 'test_macro_f1_by_band',
                                            'seconds_per_1000_texts', 'size_mb')}
                      for t, v in summary_versions.items()}, indent=1))
    for t, v in summary_versions.items():
        for part, d in v['vs_tfidf_T0'].items():
            print(f"{v['name']} - tfidf_T0 [{part}]: macro-F1 {d['macro_f1']['estimate']:+.4f} "
                  f"[{d['macro_f1']['ci_low']:+.4f}, {d['macro_f1']['ci_high']:+.4f}] "
                  f"(share B better {d['macro_f1']['share_resamples_a_better']:.2f}); top-3 {d['top3_accuracy']['estimate']:+.4f} "
                  f"[{d['top3_accuracy']['ci_low']:+.4f}, {d['top3_accuracy']['ci_high']:+.4f}]")
    print(f"total {summary['total_seconds']:.0f}s")


def _ci(d):
    return f"{d['estimate']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]"


def print_summary(s):
    print('\nversion  n_train   C    val_F1   test macro-F1 [95% CI]      accuracy                     top-3                        ECE')
    for v, d in s['versions'].items():
        t = d['test']
        print(f"{v:<8} {d['n_train']:>7} {d['C']:>4}  {d['val_macro_f1']:.4f}  {_ci(t['macro_f1'])}  "
              f"{_ci(t['accuracy'])}  {_ci(t['top3_accuracy'])}  {d['test_ece']:.4f}")
    print('\ntest macro-F1 by agreement band')
    for v, d in s['versions'].items():
        print(f'{v:<8} ' + '  '.join(f'{b}: {_ci(x)}' for b, x in d['test_macro_f1_by_band'].items()))
    print('\npaired bootstrap, macro-F1 difference A - B [95% CI] (share of resamples A better)')
    for k, c in s['paired_macro_f1_differences'].items():
        print(f'{k:<9} ' + '  '.join(f"{part}: {x['estimate']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] "
                                      f"({x['share_resamples_a_better']:.2f})" for part, x in c.items()))
    print(f"\nselected (best val macro-F1): {s['selected_version']} -> {s['saved_model']}, "
          f"{s['saved_model_size_mb']:.1f} MB; total {s['total_seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=['tfidf', 'embed'])
    ap.add_argument('--encoder', default='bge_small', choices=['bge_small', 'minilm'], help='--model embed only')
    ap.add_argument('--thresholds', nargs='+', default=['T0'], choices=['T0', 'T1', 'T2', 'T3'],
                    help='--model embed only: training versions to fit (step 4 selected T0)')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--splits-dir', default=str(REPO / 'splits'))
    ap.add_argument('--out-dir', default=str(ev.RESULTS_DIR))
    ap.add_argument('--n-boot', type=int, default=ev.N_BOOT)
    args = ap.parse_args()
    if args.model == 'tfidf':
        run_tfidf(args.data, args.splits_dir, args.out_dir, args.n_boot)
    elif args.model == 'embed':
        run_embed(args.data, args.splits_dir, args.out_dir, args.n_boot, args.encoder, args.thresholds)


if __name__ == '__main__':
    main()
