"""Tests for model E (local LLM) with a FAKE Ollama client: no Ollama, no model, no network."""

import json

import numpy as np
import pandas as pd
import pytest

from sdg_classifier import evaluate as ev
from sdg_classifier.models import local_llm as llm


class FakeClient:
    """Returns the given answers in order and records the calls. An Exception in the list is raised."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        a = self.answers[len(self.calls) - 1]
        if isinstance(a, Exception):
            raise a
        return {'message': {'content': a}}


def subset(n=4):
    return pd.DataFrame({'text_id': [f't{i}' for i in range(n)], 'doi': [f'd{i}' for i in range(n)],
                         'text': [f'excerpt number {i} about several different things in the world' for i in range(n)],
                         'sdg': [1, 13, 7, 2][:n], 'agreement_band': ['unanimous'] * n})


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize('raw, ranked, status', [
    ('{"top3": [13, 7, 11]}', [13, 7, 11], 'valid'),
    ('```json\n{"top3": [13, 7, 11]}\n```', [13, 7, 11], 'valid'),
    ('{"top3": ["13", "SDG 7", "Goal 11: Cities"]}', [13, 7, 11], 'valid'),
    ('{"top3": [{"sdg": 13}, 7.0, 11]}', [13, 7, 11], 'valid'),
    ('Here it is: {"top3": [13, 7, 11]} hope it helps', [13, 7, 11], 'partial'),  # extra text
    ('{"top3": [13, 7]}', [13, 7], 'partial'),                                      # too few
    ('{"top3": [13, 7, 11, 2]}', [13, 7, 11], 'partial'),                           # too many
    ('{"top3": [13, 13, 7]}', [13, None, 7], 'partial'),                            # duplicate keeps its rank empty
    ('{"top3": [13, 17, 7]}', [13, None, 7], 'partial'),                            # 17 is not one of the 15
    ('{"top3": [13, 7, 1', [13, 7], 'partial'),                                     # cut off: "1" could be 11
    ('{"top3": [17, 13, 7]}', [], 'invalid'),                                       # 13 is NOT promoted to rank 1
    ('{"top3": [1', [], 'invalid'),
    ('{"top3": []}', [], 'invalid'),
    ('{"top3": 13}', [], 'invalid'),
    ('{"top3": [true, 2, 3]}', [], 'invalid'),
    ('{"top3": ["3.7", 2, 3]}', [], 'invalid'),                                     # a target, not a goal number
    ('{"answer": [1, 2, 3]}', [], 'invalid'),
    ('[1, 2, 3]', [], 'invalid'),
    ('I think SDG 13', [], 'invalid'),
    ('', [], 'invalid'),
    (None, [], 'invalid'),
])
def test_parse_top3(raw, ranked, status):
    assert llm.parse_top3(raw) == (ranked, status)


# ---------------------------------------------------------------- scores and "no answer" in evaluate

def test_rank_scores():
    s = llm.rank_scores([[13, 7, 11], [13, None, 7], []])
    assert s.shape == (3, 15) and s[0, 12] == 1.0 and s[0, 6] == 0.5 and s[0, 10] == 0.33
    assert s[1, 12] == 1.0 and s[1, 6] == 0.33 and s[1].sum() == pytest.approx(1.33)
    assert (s[2] == 0).all()


def test_invalid_answer_is_wrong_even_when_the_true_sdg_is_1():
    # argmax of an all-zero row would be SDG 1: it must not count as a correct answer
    y = np.array([1, 1, 2])
    m = ev.compute_metrics(y, llm.rank_scores([[], [1, 2, 3], [2, 3, 4]]))
    assert m['accuracy'] == pytest.approx(2 / 3) and m['top3_accuracy'] == pytest.approx(2 / 3)
    assert m['n_no_answer'] == 1 and m['per_sdg']['1']['support'] == 2
    assert m['per_sdg']['1']['recall'] == 0.5 and m['per_sdg']['1']['precision'] == 1.0
    assert m['confusion_matrix']['no_answer'][0] == 1 and np.array(m['confusion_matrix']['matrix']).shape == (15, 15)


def test_missing_ranks_do_not_give_free_top3_hits():
    # only one SDG proposed: the empty ranks must not be filled with SDG 1, 2, ...
    m = ev.compute_metrics(np.array([1, 2]), llm.rank_scores([[13], [13]]))
    assert m['top3_accuracy'] == 0.0


def test_models_that_always_answer_have_no_no_answer_fields():
    p = np.full((2, 15), 1 / 15)
    m = ev.compute_metrics(np.array([1, 2]), p)
    assert 'n_no_answer' not in m and 'no_answer' not in m['confusion_matrix'] and m['accuracy'] == 0.5


# ---------------------------------------------------------------- prompt

def test_messages_are_complete_and_safe():
    system, user = llm.build_messages('A TASK force wrote [sdg_list] and [text]')
    assert system['role'] == 'system' and system['content'].startswith('ROLE:') and 'TASK' not in system['content']
    assert user['content'].startswith('TASK:') and user['content'].endswith('A TASK force wrote [sdg_list] and [text]')
    assert all(f'SDG {k} - ' in user['content'] for k in range(1, 16))
    assert 'No Poverty: End poverty' in user['content'] and '"top3"' in user['content']


# ---------------------------------------------------------------- run

def test_run_settings_and_records(tmp_path):
    client = FakeClient(['{"top3": [1, 2, 3]}', 'garbage', '{"top3": [7]}', '{"top3": [2, 3, 4]}'])
    path = tmp_path / 'raw.jsonl'
    llm.run(subset(), client, path)
    call = client.calls[0]
    assert call['model'] == 'llama3.2:3b' and call['format'] == 'json' and call['stream'] is False
    assert call['options']['temperature'] == 0 and call['options']['seed'] == 42
    records = llm.load_raw(path)
    assert [r['status'] for r in records] == ['valid', 'invalid', 'partial', 'valid']
    assert {'text_id', 'raw', 'parsed', 'seconds'} <= set(records[0]) and records[0]['parsed'] == [1, 2, 3]
    c = llm.status_counts(records)
    assert c['invalid'] == 1 and c['invalid_rate'] == 0.25 and c['not_fully_valid_rate'] == 0.5


def test_run_is_resumable(tmp_path):
    path = tmp_path / 'raw.jsonl'
    llm.run(subset(), FakeClient(['{"top3": [1, 2, 3]}'] * 2), path, limit=2)
    # the server dies on the 4th excerpt: the 3rd is kept, the 4th is not recorded
    broken = FakeClient(['{"top3": [7, 2, 3]}', ConnectionError('server stopped')])
    with pytest.raises(ConnectionError):
        llm.run(subset(), broken, path)
    assert [r['text_id'] for r in llm.load_raw(path)] == ['t0', 't1', 't2']
    last = FakeClient(['{"top3": [2, 3, 4]}'])
    assert [r['text_id'] for r in llm.run(subset(), last, path)] == ['t3'] and len(last.calls) == 1
    nothing = FakeClient([])
    assert llm.run(subset(), nothing, path) == [] and nothing.calls == []


def test_run_recovers_from_a_cut_off_line(tmp_path):
    path = tmp_path / 'raw.jsonl'
    llm.run(subset(), FakeClient(['{"top3": [1, 2, 3]}']), path, limit=1)
    with open(path, 'a') as f:
        f.write('{"text_id": "t1", "ra')  # crash in the middle of a write
    llm.run(subset(), FakeClient(['{"top3": [1, 2, 3]}'] * 3), path)
    assert [r['text_id'] for r in llm.load_raw(path)] == ['t0', 't1', 't2', 't3']


def test_run_refuses_to_mix_settings(tmp_path):
    path = tmp_path / 'raw.jsonl'
    llm.run(subset(), FakeClient(['{"top3": [1, 2, 3]}']), path, limit=1)
    with pytest.raises(ValueError):
        llm.run(subset(), FakeClient([]), path, model='another:1b')


def test_output_repeating_the_excerpt_is_not_stored(tmp_path):
    df = subset(1)
    path = tmp_path / 'raw.jsonl'
    llm.run(df, FakeClient([json.dumps({'top3': [1, 2, 3], 'why': df['text'][0]})]), path)
    rec = llm.load_raw(path)[0]
    assert rec['parsed'] == [1, 2, 3] and 'redacted' in rec['raw'] and 'excerpt number 0' not in path.read_text()


# ---------------------------------------------------------------- subset and API wrapper

def test_subset_is_balanced_saved_as_ids_and_reused(tmp_path):
    test = pd.DataFrame([{'text_id': f'{k}_{i}', 'doi': f'd{i}', 'text': 'secret text', 'sdg': k, 'agreement_band': 'clear'}
                         for k in range(1, 16) for i in range(30)])
    path = tmp_path / 'ids.csv'
    a = llm.load_or_create_subset(test, path)
    assert len(a) == 300 and (a['sdg'].value_counts() == 20).all() and a['text_id'].is_unique
    assert a['sdg'].head(10).nunique() > 1  # shuffled: a pilot on the first rows mixes SDGs
    assert list(pd.read_csv(path).columns) == ['text_id'] and 'secret' not in path.read_text()
    b = llm.load_or_create_subset(test.sample(frac=1, random_state=1).reset_index(drop=True), path)
    assert b['text_id'].tolist() == a['text_id'].tolist()


def test_predict_top3():
    assert llm.predict_top3('x', client=FakeClient(['{"top3": [6, 14, 2]}'])) == [(6, 1.0), (14, 0.5), (2, 0.33)]
    assert llm.predict_top3('x', client=FakeClient(['no idea'])) == []
