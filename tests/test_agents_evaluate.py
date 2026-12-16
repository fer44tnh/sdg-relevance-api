"""Part 3 evaluation on a tiny fake sample with fake agents: no key, no dataset, no cost."""

import json

import pandas as pd
import pytest

from sdg_agents import evaluate as ev
from sdg_agents.llm import Reply


class Fixed:
    """A fake agent that always gives `label`, at a fixed cost per call."""

    def __init__(self, name, label, cost=0.01):
        self.name, self.label, self.cost, self.calls = name, label, cost, 0

    def __call__(self, system, messages):
        self.calls += 1
        return Reply(json.dumps({'label': self.label, 'justification': 'because'}), self.name, 'fake', 100, 10, self.cost)


@pytest.fixture
def files(tmp_path):
    sample = pd.DataFrame({'text_id': ['t1', 't2', 't3', 't4'], 'sdg': [6, 6, 13, 13],
                           'labels_positive': [3, 0, 2, 1], 'labels_negative': [0, 3, 1, 2],
                           'agreement': [1.0, 1.0, 0.33, 0.33], 'human_label': [1, 0, 1, 0]})
    data = pd.DataFrame({'text_id': ['t1', 't2', 't3', 't4', 'other'], 'text': ['w1', 'w2', 'c1', 'c2', 'x'],
                         'sdg': [6, 6, 13, 13, 1]})
    sample.to_csv(tmp_path / 'sample.csv', index=False)
    data.to_csv(tmp_path / 'data.csv', sep='\t', index=False)
    return tmp_path


def test_load_sample_joins_texts_and_takes_first_n(files):
    s = ev.load_sample(files / 'data.csv', n=3, sample_file=files / 'sample.csv')
    assert list(s['text_id']) == ['t1', 't2', 't3'] and list(s['text']) == ['w1', 'w2', 'c1']


def test_missing_texts_are_reported(files):
    pd.DataFrame({'text_id': ['t1'], 'text': ['w1']}).to_csv(files / 'small.csv', index=False)
    with pytest.raises(ValueError, match='not in'):
        ev.load_sample(files / 'small.csv', sample_file=files / 'sample.csv')


def test_run_resumes_and_reports(files):
    s = ev.load_sample(files / 'data.csv', sample_file=files / 'sample.csv')
    agents = {'A': Fixed('gpt', 1), 'B': Fixed('gem', 1), 'adjudicator': Fixed('claude', 0)}
    out = files / 'out'
    ev.run(s.head(2), agents, out, 'x', log=lambda *_: None)
    ev.run(s, agents, out, 'x', log=lambda *_: None)          # continues with the other 2
    preds = pd.read_csv(out / 'x_predictions.csv')
    assert list(preds['text_id']) == ['t1', 't2', 't3', 't4'] and agents['A'].calls == 4
    assert (out / 'x_transcripts.jsonl').read_text().count('\n') == 4

    m = ev.report(s, preds, {'A': 'gpt', 'B': 'gem', 'adjudicator': 'claude'})
    assert m['n_scored'] == 4 and m['final']['accuracy'] == 0.5          # always 1; humans 1,0,1,0
    assert m['final']['recall_accepted'] == 1.0 and m['final']['recall_rejected'] == 0.0
    assert m['initial_agreement_rate'] == 1.0 and m['decided_by'] == {'agreement': 4}
    assert m['total_cost_usd'] == pytest.approx(0.08) and m['api_calls_per_excerpt'] == 2


def test_disagreement_paths_and_who_gave_way(files):
    s = ev.load_sample(files / 'data.csv', sample_file=files / 'sample.csv')
    agents = {'A': Fixed('gpt', 1), 'B': Fixed('gem', 0), 'adjudicator': Fixed('claude', 0)}
    preds = pd.read_csv(ev.run(s, agents, files / 'o', 'y', log=lambda *_: None))
    m = ev.report(s, preds, {})
    assert m['decided_by'] == {'adjudicator': 4} and m['rounds_used'] == {2: 4}
    assert m['gave_way_when_they_disagreed'] == {'nobody (adjudicated)': 4}
    assert m['agent_A_alone']['accuracy'] == 0.5 and m['final']['share_relevant'] == 0.0
    assert m['api_calls_per_excerpt'] == 7


def test_budget_cap_stops_before_the_next_excerpt(files):
    s = ev.load_sample(files / 'data.csv', sample_file=files / 'sample.csv')
    agents = {'A': Fixed('gpt', 1, cost=0.3), 'B': Fixed('gem', 1, cost=0.3), 'adjudicator': Fixed('c', 1)}
    preds = pd.read_csv(ev.run(s, agents, files / 'b', 'z', max_cost=1.0, log=lambda *_: None))
    assert len(preds) == 2          # 0.6 after one excerpt, 1.2 after two -> stop
