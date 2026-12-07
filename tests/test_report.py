"""Tests for the notebook tables (report.py) and figures (plots.py), on small fake results files in tmp_path.
No real results, no data/, no model; the plot tests are skipped when matplotlib is not installed (CI)."""

import io
import json

import numpy as np
import pandas as pd
import pytest

from sdg_classifier import report as R

SDGS = list(range(1, 16))


def ci(est, lo=None, hi=None):
    return {'estimate': est, 'ci_low': est - 0.05 if lo is None else lo, 'ci_high': est + 0.05 if hi is None else hi}


def block(f1=0.7, n=100, prob=True, note=None):
    cm = np.eye(15, dtype=int) * 5
    cm[0, 9] = 7                                    # SDG 1 -> SDG 10, the largest confusion
    cm[12, 6] = 3                                   # SDG 13 -> SDG 7
    cal = ({'meaningful': True, 'n_bins': 10, 'ece': 0.1,
            'reliability': [{'bin_low': i / 10, 'bin_high': (i + 1) / 10, 'n': i, 'mean_confidence': i / 10 + 0.05 if i else None,
                             'accuracy': 0.5 if i else None} for i in range(10)]}
           if prob else {'meaningful': False, 'reason': 'scores are not probabilities'})
    if note:
        cal['note'] = note
    return {'n': n, 'macro_f1': f1, 'accuracy': f1 + 0.01, 'top3_accuracy': 0.9,
            'per_sdg': {str(k): {'precision': 0.5, 'recall': 0.5, 'f1': k / 100, 'support': 10} for k in SDGS},
            'confusion_matrix': {'matrix': cm.tolist()},
            'ci': {'n_documents': 40, 'macro_f1': ci(f1), 'accuracy': ci(f1 + 0.01), 'top3_accuracy': ci(0.9)},
            'calibration': cal}


def write_metrics(d, stem, f1=0.7, prob=True, timing=None, size=None, note=None):
    m = {'model': stem, 'is_probability': prob, 'overall': block(f1, prob=prob, note=note),
         'by_agreement_band': {b: block(f1 - 0.1 * i, n=30 + i, prob=prob) for i, b in enumerate(R.BANDS)},
         'timing': timing, 'model_size_mb': size, 'notes': None}
    (d / f'metrics_{stem}.json').write_text(json.dumps(m))


@pytest.fixture
def results(tmp_path):
    write_metrics(tmp_path, 'tfidf_T0', 0.74, timing={'n_texts': 3866, 'seconds_per_1000_texts': 0.2})
    write_metrics(tmp_path, 'tfidf_T0_llm300', 0.78)
    write_metrics(tmp_path, 'zeroshot_bge_small', 0.43, timing={'n_texts': 1000, 'seconds_per_1000_texts': 45.0},
                  size=128.0, note='approximate: softmax over cosine similarities')
    write_metrics(tmp_path, 'llm_llama3_2_3b', 0.55, prob=False, timing={'n_texts': 300, 'seconds_per_1000_texts': 4493.0},
                  size=1925.8, note='not applicable: rank-based scores, no probabilities')
    (tmp_path / 'tfidf_threshold_experiment.json').write_text(json.dumps({
        'selected_version': 'T0', 'saved_model_size_mb': 23.0,
        'versions': {v: {'threshold': t, 'n_train': n, 'C': 3, 'val_macro_f1': 0.75, 'test_ece': 0.18,
                         'test': {'macro_f1': ci(0.74)}, 'test_macro_f1_by_band': {b: ci(0.7) for b in R.BANDS}}
                     for v, t, n in (('T0', 0.0, 100), ('T1', 0.33, 90))},
        'paired_macro_f1_differences': {'T0_vs_T1': {'overall': ci(0.003, -0.002, 0.009), 'unanimous': ci(0.02, 0.01, 0.03),
                                                     'clear': ci(0.0, -0.01, 0.01), 'narrow': ci(0.0, -0.01, 0.01)}}}))
    (tmp_path / 'compare_llm_llama3_2_3b_vs_tfidf_T0_llm300.json').write_text(json.dumps({'overall': {
        'macro_f1': {**ci(-0.24, -0.32, -0.16), 'share_resamples_a_better': 0.0},
        'accuracy': {**ci(-0.25, -0.32, -0.18), 'share_resamples_a_better': 0.0},
        'top3_accuracy': {**ci(0.01, -0.02, 0.04), 'share_resamples_a_better': 0.6}}}))
    return tmp_path


ROWS = [('A', 'A: TF-IDF', 'tfidf_T0'), ('C', 'C: zero-shot', 'zeroshot_bge_small'), ('E', 'E: LLM', 'llm_llama3_2_3b')]


def test_main_table_reads_cis_timing_size_and_cost(results):
    df = R.main_table(ROWS, results).set_index('key')
    assert df.loc['A', 'macro_f1'] == 0.74 and df.loc['A', 'macro_f1_lo'] == pytest.approx(0.69)
    assert df.loc['A', 'size_mb'] == 23.0                      # model A's size comes from the threshold file
    assert df.loc['C', 'sec_per_1000'] == 45.0 and df.loc['E', 'size_mb'] == 1925.8
    assert np.isnan(df.loc['E', 'ece']) and df.loc['A', 'ece'] == 0.1
    assert (df['cost_usd'] == 0).all()


def test_subset_rows_take_timing_and_size_from_the_full_test_run(results):
    df = R.main_table([('A', 'A', 'tfidf_T0_llm300')], results)
    assert df.loc[0, 'macro_f1'] == 0.78                        # the subset's own score...
    assert df.loc[0, 'sec_per_1000'] == 0.2 and df.loc[0, 'size_mb'] == 23.0   # ...the full-test model's time and size


def test_format_main_table_flags_approximate_and_rank_scores(results):
    t = R.format_main_table(R.main_table(ROWS, results))
    assert t.loc['A: TF-IDF', 'Macro-F1 [95% CI]'] == '0.740 [0.690, 0.790]'
    assert t.loc['C: zero-shot', 'ECE'] == '0.100 (approx.)'
    assert t.loc['E: LLM', 'ECE'].startswith('n/a (ranks')
    assert t.loc['E: LLM', 'Seconds per 1,000 texts'] == '4,493' and t.loc['A: TF-IDF', 'Seconds per 1,000 texts'] == '0.20'
    assert set(t['Cost (USD)']) == {'$0'}


@pytest.mark.parametrize('d, verdict', [(ci(0.05, 0.01, 0.09), 'X is higher'), (ci(-0.05, -0.09, -0.01), 'X is lower'),
                                        (ci(0.01, -0.02, 0.04), 'no reliable difference')])
def test_describe_difference(d, verdict):
    s = R.describe_difference('X', 'Y', d)
    assert verdict in s and s.startswith('X - Y, macro-F1: ')


def test_comparison_table(results):
    t = R.comparison_table([('llm_llama3_2_3b', 'tfidf_T0_llm300')], results, labels={'llm_llama3_2_3b': 'E'})
    assert list(t['metric']) == ['macro-F1', 'accuracy', 'top-3'] and (t['A'] == 'E').all()
    assert list(t['CI excludes 0']) == [True, True, False]


def test_threshold_table_and_sentences(results):
    exp = R.load_json('tfidf_threshold_experiment.json', results)
    t = R.threshold_table(exp)
    assert list(t.index) == ['T0', 'T1'] and t.loc['T1', 'training excerpts'] == 90
    lines = R.threshold_sentences(exp)
    assert 'no reliable difference' in lines[0]
    assert lines[-1] == 'Per agreement band: 1 of 3 paired differences have a 95% CI that excludes 0.'


def test_band_table_and_per_sdg_f1(results):
    b = R.band_table(ROWS[:2], results)
    assert len(b) == 6 and list(b['band'][:3]) == R.BANDS
    f1 = R.per_sdg_f1(ROWS, results)
    assert f1.shape == (3, 15) and f1.loc['A: TF-IDF', 15] == 0.15


def test_top_confusions_skips_the_diagonal(results):
    cm = R.confusion_frame('tfidf_T0', results)
    top = R.top_confusions(cm, k=2, names={1: 'one', 10: 'ten', 13: 'thirteen', 7: 'seven'})
    assert list(zip(top['true SDG'], top['predicted SDG'], top['count'])) == [(1, 10, 7), (13, 7, 3)]
    assert top.loc[0, 'share of true SDG'] == pytest.approx(7 / 12) and top.loc[0, 'predicted name'] == 'ten'


def test_reliability_frame(results):
    assert R.reliability_frame('llm_llama3_2_3b', results) is None
    r = R.reliability_frame('tfidf_T0', results)
    assert len(r) == 10 and r['share_of_texts'].sum() == pytest.approx(1)


def toy_summary():
    rows = [{'split': s, 'sdg': k, 'agreement_band': b, 'n': 2 if s == 'train' else 1}
            for s in R.SPLITS for k in SDGS for b in R.BANDS]
    return {'label_construction': {'overall': {'total': 10, 'kept': 8, 'dropped_rejected': 1, 'dropped_tie': 1},
                                   'per_sdg': {str(k): {'total': 4, 'kept': 3, 'dropped_rejected': 1, 'dropped_tie': 0} for k in SDGS}},
            'per_split': {'train': {'excerpts': 90, 'documents': 9}, 'val': {'excerpts': 45, 'documents': 4},
                          'test': {'excerpts': 45, 'documents': 4}},
            'counts': rows}


def test_data_tables():
    s = toy_summary()
    lt = R.label_table(s)
    assert lt.loc['all', 'kept_share'] == 0.8 and len(lt) == 16
    assert R.split_table(s).loc['train', 'share_of_excerpts'] == 0.5
    t = R.sdg_split_table(s)
    assert list(t.columns) == ['train', 'val', 'test', 'total'] and t.loc[1, 'total'] == 12
    counts, shares = R.band_mix_table(s)
    assert counts.loc['train', 'clear'] == 30 and np.allclose(shares.sum(axis=1), 1)


# ---------------------------------------------------------------- figures (matplotlib only)

def _render(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    return buf.getvalue()[:4] == b'\x89PNG'


def test_figures_render(results):
    pytest.importorskip('matplotlib')
    from sdg_classifier import plots as P
    table = R.main_table(ROWS, results)
    assert _render(P.plot_f1_vs_time([('t', table), ('u', table)]))
    assert _render(P.plot_band_bars([('t', R.band_table(ROWS, results))]))
    assert _render(P.plot_heatmaps([('t', R.per_sdg_f1(ROWS, results))]))
    assert _render(P.plot_confusion(R.confusion_frame('tfidf_T0', results), 't'))
    rel = R.reliability_frame('tfidf_T0', results)
    assert _render(P.plot_reliability({'A': rel, 'B': rel}, 't'))
    with pytest.raises(ValueError):
        P.plot_reliability({k: rel for k in 'ABCD'}, 't')


def test_time_plot_leaves_out_models_without_timing(results):
    pytest.importorskip('matplotlib')
    from sdg_classifier import plots as P
    table = R.main_table(ROWS, results)
    table.loc[0, 'sec_per_1000'] = np.nan
    fig = P.plot_f1_vs_time([('t', table)])
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert len(texts) == 2 and not any(t.startswith('A:') for t in texts)
