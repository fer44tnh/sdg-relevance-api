"""Tests for scripts/evaluate_judge.py on a small fake OSDG file: no key, no cost."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    'evaluate_judge', Path(__file__).resolve().parent.parent / 'scripts' / 'evaluate_judge.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class AlwaysRelevant:
    """Fake OpenAI client that always answers {"label": 1}."""

    def __init__(self):
        self.calls = 0
        usage = SimpleNamespace(input_tokens=237, output_tokens=7,
                                input_tokens_details=SimpleNamespace(cached_tokens=0))
        self.responses = SimpleNamespace(create=lambda **kw: self._answer(usage))

    def _answer(self, usage):
        self.calls += 1
        return SimpleNamespace(output_text='{"label": 1}', usage=usage)


@pytest.fixture
def osdg_file(tmp_path):
    rows = []
    for sdg in range(1, 17):            # includes SDG 16, which must be filtered out
        for j in range(10):
            pos, neg = [(3, 0), (2, 1), (1, 2), (0, 3), (2, 2)][j % 5]   # (2, 2) is a tie
            rows.append({'doi': f'doc{sdg}', 'text_id': f't{sdg}_{j}', 'text': f'Excerpt {j} about goal {sdg}.',
                         'sdg': sdg, 'labels_negative': neg, 'labels_positive': pos,
                         'agreement': abs(pos - neg) / (pos + neg)})
    path = tmp_path / 'osdg.csv'
    pd.DataFrame(rows).to_csv(path, sep='\t', index=False)   # real OSDG files are tab-separated
    return path


def test_load_drops_ties_and_unknown_sdgs(osdg_file):
    df = ev.load_osdg(osdg_file)
    assert set(df['sdg']) == set(range(1, 16))
    assert (df['labels_positive'] != df['labels_negative']).all()
    assert set(df['human_label']) == {0, 1}


def test_sample_is_balanced_and_reproducible(osdg_file):
    df = ev.load_osdg(osdg_file)
    a, b = ev.balanced_sample(df, 60), ev.balanced_sample(df, 60)
    assert len(a) == 60 and list(a['text_id']) == list(b['text_id'])
    assert a['human_label'].mean() == 0.5
    assert a['sdg'].nunique() == 15


def test_run_is_resumable_and_respects_budget(osdg_file, tmp_path):
    sample = ev.balanced_sample(ev.load_osdg(osdg_file), 30)
    out = tmp_path / 'preds.csv'
    fake = AlwaysRelevant()

    ev.run_judge(sample, out, max_cost=0.002, client=fake)      # cap hit after 4 calls (4 x $0.00053)
    first = len(pd.read_csv(out))
    assert first == 4

    ev.run_judge(sample, out, max_cost=1.0, client=fake)        # resume: only the remaining ones
    assert len(pd.read_csv(out)) == 30 and fake.calls == 30


def test_report_metrics(osdg_file, tmp_path):
    sample = ev.balanced_sample(ev.load_osdg(osdg_file), 30)
    out = tmp_path / 'preds.csv'
    ev.run_judge(sample, out, client=AlwaysRelevant())
    m = ev.report(sample, pd.read_csv(out))
    # An LLM that always says "relevant" agrees with every accepted excerpt and no rejected one.
    assert m['recall_accepted'] == 1.0 and m['recall_rejected'] == 0.0
    assert m['accuracy'] == 0.5 and m['cohen_kappa'] == 0.0
    assert m['total_cost_usd'] == pytest.approx(30 * 0.00053, abs=1e-4)
