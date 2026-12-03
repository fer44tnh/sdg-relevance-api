"""Tests for sdg_classifier.plots (skipped when matplotlib is not installed) and evaluate.macro_f1_of."""

import json

import pandas as pd
import pytest

from sdg_classifier.evaluate import macro_f1_of


def test_macro_f1_of_reads_metrics_or_returns_none(tmp_path):
    (tmp_path / 'metrics_toy.json').write_text(json.dumps({'overall': {'macro_f1': 0.5}}))
    assert macro_f1_of(tmp_path, 'toy') == 0.5
    assert macro_f1_of(tmp_path, 'not_run') is None


@pytest.mark.parametrize('ns', [[16], [8, 16, 32]])
def test_plot_learning_curve_writes_png(tmp_path, ns):
    pytest.importorskip('matplotlib')
    from sdg_classifier.plots import plot_learning_curve
    rows = [{'method': m, 'n_per_sdg': n, 'macro_f1': 0.6, 'macro_f1_ci_low': 0.55, 'macro_f1_ci_high': 0.64}
            for m in ('setfit', 'frozen_encoder_lr') for n in ns]
    csv = tmp_path / 'curve.csv'
    pd.DataFrame(rows).to_csv(csv, index=False)
    png = plot_learning_curve(csv, {'tfidf_T0': 0.74, 'embed_x_T0': 0.73, 'not_run': None})
    assert png == tmp_path / 'curve.png' and png.read_bytes()[:4] == b'\x89PNG'
