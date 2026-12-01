"""Tests use a fake OpenAI client: no key needed, no paid calls."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sdg_api import judge
from sdg_api.api import app
from sdg_api.prompts import render_judge_v3, split_instructions_input

TEXT = 'Access to clean drinking water in rural villages has doubled since 2015.'


class FakeClient:
    """Mimics client.responses.create(): returns the given answers one by one."""

    def __init__(self, *answers, input_tokens=237, cached=0, output_tokens=7):
        self.answers = list(answers)
        self.calls = 0
        usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                input_tokens_details=SimpleNamespace(cached_tokens=cached))
        self.responses = SimpleNamespace(create=self._create)
        self._usage = usage

    def _create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(output_text=self.answers.pop(0), usage=self._usage)


@pytest.fixture
def api(monkeypatch):
    def use(fake):
        monkeypatch.setattr(judge, 'get_client', lambda: fake)
        return TestClient(app)
    return use


# --- API behaviour -------------------------------------------------------

def test_health_needs_no_key():
    r = TestClient(app).get('/health')
    assert r.status_code == 200 and r.json()['valid_sdgs'] == list(range(1, 16))


def test_relevant(api):
    r = api(FakeClient('{"label": 1}')).post('/classify', json={'text': TEXT, 'sdg': 6})
    body = r.json()
    assert r.status_code == 200
    assert body['label'] == 1 and body['decision'] == 'relevant' and body['n_api_calls'] == 1


def test_not_relevant(api):
    body = api(FakeClient('{"label": 0}')).post('/classify', json={'text': TEXT, 'sdg': 13}).json()
    assert body['label'] == 0 and body['decision'] == 'not relevant'


@pytest.mark.parametrize('payload', [
    {'text': TEXT, 'sdg': 16},     # outside 1-15
    {'text': TEXT, 'sdg': 0},
    {'text': '', 'sdg': 6},        # empty
    {'text': '   ', 'sdg': 6},     # blank
    {'sdg': 6},                    # missing text
])
def test_invalid_input_is_422_and_makes_no_call(api, payload):
    fake = FakeClient('{"label": 1}')
    assert api(fake).post('/classify', json=payload).status_code == 422
    assert fake.calls == 0


def test_retry_then_success_bills_both_calls(api):
    body = api(FakeClient('I think it is relevant', '{"label": 1}')).post(
        '/classify', json={'text': TEXT, 'sdg': 6}).json()
    assert body['n_api_calls'] == 2 and body['usage']['input_tokens'] == 2 * 237


def test_no_valid_label_is_502_and_reports_cost(api):
    r = api(FakeClient('maybe', 'maybe', 'maybe')).post('/classify', json={'text': TEXT, 'sdg': 6})
    detail = r.json()['detail']
    assert r.status_code == 502
    assert detail['n_api_calls'] == judge.MAX_ATTEMPTS and detail['cost_usd'] > 0


# --- Parsing, cost and prompt ------------------------------------------

@pytest.mark.parametrize('raw, expected', [
    ('{"label": 1}', 1),
    ('{"label": 0}', 0),
    ('```json\n{"label": 1}\n```', 1),   # markdown fences are tolerated
])
def test_parse_label(raw, expected):
    assert judge.parse_label(raw) == expected


@pytest.mark.parametrize('raw', ['{"label": 2}', '{"answer": 1}', 'yes'])
def test_parse_label_rejects(raw):
    with pytest.raises(ValueError):
        judge.parse_label(raw)


def test_cost_matches_notebook_example():
    # 237 input + 7 output tokens on GPT-4.1 = $0.00053 (the notebook's recorded call)
    u = {'input_tokens': 237, 'cached_input_tokens': 0, 'output_tokens': 7}
    assert round(judge.compute_cost(u), 8) == 0.00053


def test_cached_tokens_are_cheaper():
    full = judge.compute_cost({'input_tokens': 1000, 'cached_input_tokens': 0, 'output_tokens': 0})
    cached = judge.compute_cost({'input_tokens': 1000, 'cached_input_tokens': 1000, 'output_tokens': 0})
    assert cached < full


def test_excerpt_containing_task_does_not_break_split():
    text = 'The TASK FORCE ON CLIMATE-RELATED FINANCIAL DISCLOSURES recommends scenario analysis.'
    instructions, input_text = split_instructions_input(render_judge_v3(13, text))
    assert 'ROLE' in instructions and text in input_text and 'TASK' not in instructions


@pytest.mark.parametrize('prompt_file', sorted((Path(__file__).resolve().parent.parent / 'prompts' / 'judge').glob('*.txt')),
                         ids=lambda p: p.stem)
def test_every_prompt_file_renders(prompt_file, monkeypatch):
    """Each prompt variant has exactly one TASK marker and no unfilled placeholder."""
    import sdg_api.prompts as prompts
    template = prompt_file.read_text(encoding='utf-8')
    assert template.count('TASK') == 1
    monkeypatch.setattr(prompts, 'JUDGE_TEMPLATE', template)
    instructions, input_text = prompts.split_instructions_input(prompts.render_judge_v3(7, TEXT))
    assert instructions.startswith('ROLE') and TEXT in input_text
