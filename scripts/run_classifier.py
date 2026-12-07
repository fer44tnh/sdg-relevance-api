"""Single CLI entry point for Part 2 classifiers.

Usage (from the repo root):
    python scripts/run_classifier.py --model tfidf
    python scripts/run_classifier.py --model embed [--encoder bge_small|minilm] [--thresholds T0 ...]
    python scripts/run_classifier.py --model zeroshot [--encoder bge_small|minilm]
    python scripts/run_classifier.py --model setfit [--n-per-sdg 8 16 ...] [--num-iterations 5]
    python scripts/run_classifier.py --model llm [--prepare-only] [--limit 10]     (needs Ollama running)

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


def run_zeroshot(data, splits_dir, out_dir, n_boot, encoder_name, timing_n=1000):
    """Model C: cosine similarity to the 15 UN goal statements, softmax with tau tuned on val (log-loss)."""
    import numpy as np

    from sdg_classifier.models import embeddings as emb
    from sdg_classifier.models import zeroshot as zs

    t_start = time.perf_counter()
    val, test = (load_split(data, s, splits_dir) for s in ('val', 'test'))
    encoder = emb.load_encoder(encoder_name)
    X_val = emb.embed_cached(encoder_name, val['text_id'], val['text'], encoder=encoder)
    X_test = emb.embed_cached(encoder_name, test['text_id'], test['text'], encoder=encoder)
    descriptions = zs.load_descriptions()
    D = zs.embed_descriptions(encoder, descriptions)

    S_val, S_test = zs.similarity(X_val, D), zs.similarity(X_test, D)
    tau, curve = zs.tune_tau(S_val, val['sdg'].to_numpy())
    val_probs = zs.softmax(S_val, tau)
    val_m = ev.compute_metrics(val['sdg'].to_numpy(), val_probs)
    print(f"tau = {tau:.4f} (val log-loss {zs.log_loss(val['sdg'], val_probs):.4f}; uniform would be {np.log(15):.4f}) | "
          f"val macro-F1 {val_m['macro_f1']:.4f}, top-3 {val_m['top3_accuracy']:.4f}")
    print(f'cosine similarity on test: min {S_test.min():.3f}, median {np.median(S_test):.3f}, max {S_test.max():.3f}; '
          f'median gap top1 - top2 {np.median(np.diff(np.sort(S_test, axis=1)[:, -2:], axis=1)):.4f}')

    name = f'zeroshot_{encoder_name}'
    preds = ev.load_predictions(ev.save_predictions(name, test['text_id'], zs.softmax(S_test, tau), out_dir))
    path = zs.save_model(D, tau, encoder_name, zs.model_path(encoder_name))
    rng = np.random.default_rng(ev.SEED)
    timing_texts = test['text'].iloc[rng.choice(len(test), min(timing_n, len(test)), replace=False)].tolist()
    timing = ev.time_inference(lambda x: zs.predict_proba_texts(x, encoder, D, tau), timing_texts)
    timing['note'] = f'encode (batch {emb.BATCH_SIZE}) + similarity + softmax, {len(timing_texts)} random test texts, no cache'
    size = {'encoder_mb': emb.encoder_size_mb(encoder_name), 'descriptions_and_tau_mb': ev.model_size_mb(path)}
    size['total_mb'] = size['encoder_mb'] + size['descriptions_and_tau_mb']
    notes = {
        'training': 'none: no OSDG labels used; only tau (1 number) fitted on the validation set by log-loss',
        'descriptions': 'UN goal statements (prompts/sdg_description.json, "<name>: <goal>"), so this tests the '
                        "encoder's prior knowledge of the SDGs, not anything learned from the dataset",
        'encoder': emb.ENCODERS[encoder_name], 'tau': tau, 'val_log_loss': zs.log_loss(val['sdg'], val_probs),
        'scores': 'softmax(cosine similarity / tau): pseudo-probabilities; tau does not change the ranking, so '
                  'macro-F1 / accuracy / top-3 do not depend on it', 'size_breakdown_mb': size}
    m = ev.write_metrics(name, test, preds, is_probability=True, timing=timing, size_mb=size['total_mb'], notes=notes,
                         calibration_note='approximate: pseudo-probabilities from a softmax over cosine similarities, '
                                          'with one temperature fitted on val', n_boot=n_boot, out_dir=out_dir)
    comps = {}
    for other in ('tfidf_T0', f'embed_{encoder_name}_T0'):
        other_path = Path(out_dir) / f'preds_{other}.csv'
        if other_path.exists():
            comps[other] = ev.write_comparison(name, other, test, preds, ev.load_predictions(other_path),
                                               n_boot=n_boot, out_dir=out_dir)

    summary = {'model': name, 'tau': tau, 'tau_curve_val_log_loss': curve, 'descriptions': descriptions,
               'notes': notes, 'total_seconds': time.perf_counter() - t_start,
               'val': {k: val_m[k] for k in ('macro_f1', 'accuracy', 'top3_accuracy')},
               'test': {k: m['overall']['ci'][k] for k in ('macro_f1', 'accuracy', 'top3_accuracy')},
               'test_ece_approximate': m['overall']['calibration']['ece'],
               'test_by_band': {b: {k: d['ci'][k] for k in ('macro_f1', 'top3_accuracy')}
                                for b, d in m['by_agreement_band'].items()},
               'per_sdg_f1': {k: v['estimate'] for k, v in m['overall']['ci']['per_sdg_f1'].items()},
               'paired_vs': {o: {'overall': c['overall'], **c['by_agreement_band']} for o, c in comps.items()}}
    (Path(out_dir) / f'{name}_summary.json').write_text(json.dumps(summary, indent=2))

    o = m['overall']
    print(f"\ntest: macro-F1 {_ci(o['ci']['macro_f1'])}  accuracy {_ci(o['ci']['accuracy'])}  "
          f"top-3 {_ci(o['ci']['top3_accuracy'])}  ECE (approx.) {o['calibration']['ece']:.4f}")
    for b, d in m['by_agreement_band'].items():
        print(f"  {b:<9} n={d['n']:>4}  macro-F1 {_ci(d['ci']['macro_f1'])}  top-3 {_ci(d['ci']['top3_accuracy'])}")
    print('per-SDG F1: ' + '  '.join(f"{k}:{v['f1']:.3f}" for k, v in o['per_sdg'].items()))
    cm = np.array(o['confusion_matrix']['matrix'])
    print('predicted-label counts: ' + '  '.join(f'{k}:{n}' for k, n in zip(SDGS, cm.sum(axis=0))))
    for other, c in comps.items():
        for part, d in [('overall', c['overall']), *c['by_agreement_band'].items()]:
            print(f"{name} - {other} [{part}]: macro-F1 {d['macro_f1']['estimate']:+.4f} "
                  f"[{d['macro_f1']['ci_low']:+.4f}, {d['macro_f1']['ci_high']:+.4f}]  top-3 "
                  f"{d['top3_accuracy']['estimate']:+.4f} [{d['top3_accuracy']['ci_low']:+.4f}, {d['top3_accuracy']['ci_high']:+.4f}]")
    print(f"timing {timing['seconds_per_1000_texts']:.1f} s / 1000 texts; size {size['total_mb']:.1f} MB; "
          f"total {summary['total_seconds']:.0f}s")


def run_setfit(data, splits_dir, out_dir, n_boot, encoder_name, n_grid, num_iterations):
    """Model D: SetFit on N excerpts per SDG (from T0), for each N in n_grid. For context, the same N samples
    also train a logistic regression on the FROZEN cached encoder vectors (model B's recipe, C tuned on val),
    which shows what the fine-tuning itself adds. Appends to results/part2/setfit_learning_curve.csv."""
    import numpy as np

    from sdg_classifier.models import embeddings as emb
    from sdg_classifier.models import setfit_model as sf

    splits = {s: load_split(data, s, splits_dir) for s in ('train', 'val', 'test')}
    train_all, val, test = splits['train'], splits['val'], splits['test']
    X_train = emb.embed_cached(encoder_name, train_all['text_id'], train_all['text'])
    X_val = emb.embed_cached(encoder_name, val['text_id'], val['text'])
    X_test = emb.embed_cached(encoder_name, test['text_id'], test['text'])
    pos = {t: i for i, t in enumerate(train_all['text_id'])}
    others = {o: ev.load_predictions(Path(out_dir) / f'preds_{o}.csv')
              for o in ('tfidf_T0', f'embed_{encoder_name}_T0') if (Path(out_dir) / f'preds_{o}.csv').exists()}

    rows = []
    for n in n_grid:
        few = sf.sample_few_shot(train_all, n)
        print(f'\nN={n}: {len(few)} training excerpts ({few["sdg"].value_counts().min()}-{few["sdg"].value_counts().max()} per SDG)',
              flush=True)

        # frozen-encoder baseline on the same sample (seconds)
        idx = [pos[t] for t in few['text_id']]
        best_C, clf, _ = emb.tune_C(X_train[idx], few['sdg'], X_val, val['sdg'])
        frozen_name = f'frozenlr_{encoder_name}_N{n}'
        frozen_preds = ev.load_predictions(ev.save_predictions(frozen_name, test['text_id'],
                                                               emb.predict_proba_sdg(clf, X_test), out_dir))
        mf = ev.write_metrics(frozen_name, test, frozen_preds, notes={'n_per_sdg': n, 'n_train': len(few), 'C': best_C,
                              'what': 'logistic regression on frozen cached embeddings, same few-shot sample as SetFit',
                              'caveat': f'C is tuned on the full labelled validation set ({len(val):,} excerpts), which '
                                        'SetFit does not use: not strictly few-shot, and an advantage for this baseline'},
                              n_boot=n_boot, out_dir=out_dir)

        # SetFit
        model = sf.build_model(encoder_name)
        t0 = time.perf_counter()
        sf.train(model, few['text'], few['sdg'], num_iterations=num_iterations)
        train_s = time.perf_counter() - t0
        path = sf.save(model, sf.model_dir(encoder_name, n))
        name = f'setfit_{encoder_name}_N{n}'
        t0 = time.perf_counter()
        scores = sf.predict_proba_sdg(model, test['text'])
        pred_s = time.perf_counter() - t0
        timing = {'n_texts': len(test), 'seconds': pred_s, 'seconds_per_1000_texts': pred_s * 1000 / len(test),
                  'note': 'encode with the fine-tuned body + head, full test set, no cache'}
        preds = ev.load_predictions(ev.save_predictions(name, test['text_id'], scores, out_dir))
        m = ev.write_metrics(name, test, preds, timing=timing, size_mb=ev.model_size_mb(path),
                             notes={'n_per_sdg': n, 'n_train': len(few), 'num_iterations': num_iterations,
                                    'batch_size': sf.BATCH_SIZE, 'num_epochs': sf.NUM_EPOCHS, 'seed': sf.SEED,
                                    'train_seconds': train_s, 'base_encoder': emb.ENCODERS[encoder_name],
                                    'sample': 'nested stratified sample of T0 (all accepted training excerpts)'},
                             n_boot=n_boot, out_dir=out_dir)
        for o, p in {frozen_name: frozen_preds, **others}.items():
            ev.write_comparison(name, o, test, preds, p, n_boot=n_boot, out_dir=out_dir)

        for method, mm, secs in (('setfit', m, train_s), ('frozen_encoder_lr', mf, None)):
            ci = mm['overall']['ci']
            rows.append({'method': method, 'n_per_sdg': n, 'n_train': len(few), 'train_seconds': secs,
                         **{f'{k}{suf}': ci[k][key] for k in ('macro_f1', 'accuracy', 'top3_accuracy')
                            for suf, key in (('', 'estimate'), ('_ci_low', 'ci_low'), ('_ci_high', 'ci_high'))},
                         **{f'macro_f1_{b}': d['macro_f1'] for b, d in mm['by_agreement_band'].items()}})
            print(f"  {method:<18} macro-F1 {_ci(ci['macro_f1'])}  top-3 {_ci(ci['top3_accuracy'])}"
                  + (f'  (train {secs / 60:.1f} min, predict test {pred_s / 60:.1f} min)' if secs else ''), flush=True)

    curve_path = Path(out_dir) / 'setfit_learning_curve.csv'
    new = pd.DataFrame(rows)
    if curve_path.exists():  # keep rows from earlier runs at other N
        old = pd.read_csv(curve_path)
        old = old[~old.set_index(['method', 'n_per_sdg']).index.isin(new.set_index(['method', 'n_per_sdg']).index)]
        new = pd.concat([old, new])
    new.sort_values(['method', 'n_per_sdg']).to_csv(curve_path, index=False)
    from sdg_classifier.plots import plot_learning_curve
    png = plot_learning_curve(curve_path, {o: ev.macro_f1_of(out_dir, o) for o in
                              ('tfidf_T0', f'embed_{encoder_name}_T0', f'zeroshot_{encoder_name}')})
    print(f'\nlearning curve -> {curve_path}, {png}')


LLM_REFERENCE_MODELS = ['tfidf_T0', 'embed_bge_small_T0', 'zeroshot_bge_small', 'setfit_bge_small_N16']  # A, B, C, D


def run_llm(data, splits_dir, out_dir, n_boot, model, limit, prepare_only):
    """Model E: local LLM (Ollama) on the 300-excerpt subset. Always (re)scores models A-D on the same 300
    first. Resumable: asks only for excerpts not yet in llm_raw.jsonl; evaluates once all are answered."""
    from sdg_classifier.models import local_llm as llm

    out = Path(out_dir)
    subset = llm.load_or_create_subset(load_split(data, 'test', splits_dir), out / 'llm_subset_ids.csv')
    n = len(subset)
    print(f'subset: {n} test excerpts, {subset["sdg"].value_counts().min()}-{subset["sdg"].value_counts().max()} per SDG, '
          f'{subset["doi"].nunique()} documents; bands ' + ', '.join(f'{b} {(subset["agreement_band"] == b).sum()}' for b in ev.BANDS))

    refs = {}
    for name in LLM_REFERENCE_MODELS:
        preds = ev.load_predictions(out / f'preds_{name}.csv')
        refs[name] = preds[preds['text_id'].isin(subset['text_id'])]
        note = 'approximate: softmax over cosine similarities, one temperature fitted on val' if name.startswith('zeroshot') else None
        m = ev.write_metrics(f'{name}_llm{n}', subset, refs[name], calibration_note=note, n_boot=n_boot, out_dir=out,
                             notes=f'{name} scored on the {n} excerpts of llm_subset_ids.csv (balanced by SDG), for comparison with the LLM')
        print(f"  {name:<22} macro-F1 {_ci(m['overall']['ci']['macro_f1'])}  accuracy {_ci(m['overall']['ci']['accuracy'])}  "
              f"top-3 {_ci(m['overall']['ci']['top3_accuracy'])}")
    if prepare_only:
        return

    client = llm.get_client()
    raw_path = out / 'llm_raw.jsonl'
    new = llm.run(subset, client, raw_path, model=model, limit=limit,
                  progress=lambda i, k, r: print(f"  {i}/{k}  {r['seconds']:.1f}s  {r['status']}", flush=True))
    records = [r for r in llm.load_raw(raw_path) if r['text_id'] in set(subset['text_id'])]
    if new:
        secs = [r['seconds'] for r in new]
        print(f'{len(new)} new answers: first {secs[0]:.1f}s (includes loading the model), mean {sum(secs) / len(secs):.1f}s'
              + (f', mean without the first {sum(secs[1:]) / len(secs[1:]):.1f}s, max {max(secs[1:]):.1f}s' if len(secs) > 1 else ''))
    print(f'answered {len(records)}/{n}; {llm.status_counts(records)}')
    if len(records) < n:
        print('not complete: run again to continue (answered excerpts are skipped)')
        return

    by_id = {r['text_id']: r for r in records}
    ordered = [by_id[t] for t in subset['text_id']]
    scores = llm.rank_scores([r['parsed'] for r in ordered])
    name = 'llm_' + model.replace(':', '_').replace('.', '_')
    preds = ev.load_predictions(ev.save_predictions(name, subset['text_id'], scores, out))
    total = sum(r['seconds'] for r in ordered)
    timing = {'n_texts': n, 'seconds': total, 'seconds_per_1000_texts': total * 1000 / n, 'note': 'one Ollama call per excerpt, CPU'}
    info = next((x for x in client.list()['models'] if x['model'] == model), None)
    notes = {'model': model, 'digest': info['digest'] if info else None, 'options': llm.OPTIONS,
             'prompt': 'prompts/multiclass/top3_v1.txt', 'run_key': llm.run_key(model), 'answers': llm.status_counts(records),
             'scores': 'rank-based (1.0 / 0.5 / 0.33), not probabilities; invalid answers count as wrong for top-1 and top-3',
             'subset': f'{n} test excerpts balanced by SDG (seed {llm.SEED}); not comparable with full-test macro-F1'}
    m = ev.write_metrics(name, subset, preds, is_probability=False, timing=timing, notes=notes, n_boot=n_boot, out_dir=out,
                         size_mb=info['size'] / 1024 ** 2 if info else None,
                         calibration_note='not applicable: rank-based scores, no probabilities')
    print(f"  {name:<22} macro-F1 {_ci(m['overall']['ci']['macro_f1'])}  accuracy {_ci(m['overall']['ci']['accuracy'])}  "
          f"top-3 {_ci(m['overall']['ci']['top3_accuracy'])}")
    for other, p in refs.items():
        c = ev.write_comparison(name, f'{other}_llm{n}', subset, preds, p, n_boot=n_boot, out_dir=out)['overall']
        print(f"  {name} - {other}: macro-F1 {_ci(c['macro_f1'])}  accuracy {_ci(c['accuracy'])}  top-3 {_ci(c['top3_accuracy'])}")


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
    ap.add_argument('--model', required=True, choices=['tfidf', 'embed', 'zeroshot', 'setfit', 'llm'])
    ap.add_argument('--encoder', default='bge_small', choices=['bge_small', 'minilm'],
                    help='--model embed / zeroshot / setfit')
    ap.add_argument('--n-per-sdg', nargs='+', type=int, default=[16], help='--model setfit only')
    ap.add_argument('--llm-model', default='llama3.2:3b', help='--model llm only: Ollama model tag')
    ap.add_argument('--limit', type=int, default=None, help='--model llm only: ask at most this many new excerpts (pilot: 10)')
    ap.add_argument('--prepare-only', action='store_true',
                    help='--model llm only: save the subset IDs and score models A-D on it, without calling the LLM')
    ap.add_argument('--num-iterations', type=int, default=5, help='--model setfit only')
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
    elif args.model == 'zeroshot':
        run_zeroshot(args.data, args.splits_dir, args.out_dir, args.n_boot, args.encoder)
    elif args.model == 'setfit':
        run_setfit(args.data, args.splits_dir, args.out_dir, args.n_boot, args.encoder, args.n_per_sdg,
                   args.num_iterations)
    elif args.model == 'llm':
        run_llm(args.data, args.splits_dir, args.out_dir, args.n_boot, args.llm_model, args.limit, args.prepare_only)


if __name__ == '__main__':
    main()
