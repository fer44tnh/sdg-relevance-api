"""The discussion loop with scripted fake agents: no key, no network, no cost."""

import json

import pytest

from sdg_agents import discussion, prompts as P
from sdg_agents.llm import RefusalError, Reply


class Scripted:
    """A fake chat that answers with the next label in `labels` and records the prompts it saw."""

    def __init__(self, name, labels, cost=0.001):
        self.name, self.labels, self.cost, self.seen = name, list(labels), cost, []

    def __call__(self, system, messages):
        self.seen.append(messages[0]['content'])
        item = self.labels.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps({'label': item, 'justification': f'{self.name} says {item}'})
        return Reply(text, self.name, 'fake', 100, 20, self.cost)


def run(a, b, j=None, **kw):
    return discussion.discuss('Clean water for villages.', 6, a, b, j or Scripted('J', []), **kw)


def test_agreement_in_round_0_stops_immediately():
    r = run(Scripted('A', [1]), Scripted('B', [1]))
    assert (r['label'], r['decided_by'], r['rounds_used'], r['gave_way']) == (1, 'agreement', 0, 'no disagreement')
    assert r['n_api_calls'] == 2 and r['cost_usd'] == pytest.approx(0.002)


def test_round_0_is_independent():
    a, b = Scripted('A', [1]), Scripted('B', [1])
    run(a, b)
    assert '[Annotator' not in a.seen[0] and '[Annotator' not in b.seen[0]


def test_b_gives_way_in_round_1_and_sees_a_turn():
    a, b = Scripted('A', [1, 1]), Scripted('B', [0, 1])
    r = run(a, b)
    assert (r['label'], r['decided_by'], r['rounds_used'], r['gave_way']) == (1, 'agreement', 1, 'B')
    assert r['changed_mind'] == {'A': False, 'B': True}
    assert '[Annotator A, round 1]' in b.seen[1]      # B saw A's round-1 turn
    assert '[Annotator B, round 0]' in a.seen[1]      # A saw B's independent judgement
    assert len(r['turns']) == 4


def test_no_convergence_goes_to_adjudicator():
    a, b, j = Scripted('A', [1, 1, 1]), Scripted('B', [0, 0, 0]), Scripted('J', [0])
    r = run(a, b, j)
    assert (r['label'], r['decided_by'], r['rounds_used'], r['gave_way']) == (0, 'adjudicator', 2, 'nobody (adjudicated)')
    assert r['models']['adjudicator'] == 'J'
    assert r['n_api_calls'] == 7 and len(r['turns']) == 7
    assert sum(j.seen[0].count(f'[Annotator {w}, round') for w in 'AB') == 6   # saw all six turns


def test_swap_counts_both_as_changed():
    # A 1->0 and B 0->1 in round 1: still disagree; then both settle on 1 in round 2
    r = run(Scripted('A', [1, 0, 1]), Scripted('B', [0, 1, 1]))
    assert r['decided_by'] == 'agreement' and r['rounds_used'] == 2 and r['gave_way'] == 'B'


def test_max_rounds_zero_adjudicates_right_away():
    r = run(Scripted('A', [1]), Scripted('B', [0]), Scripted('J', [1]), max_rounds=0)
    assert (r['decided_by'], r['rounds_used'], r['n_api_calls']) == ('adjudicator', 0, 3)


def test_bad_json_is_retried_and_counted():
    r = run(Scripted('A', ['not json', '{"label": 7}', 1]), Scripted('B', [1]))
    assert r['label'] == 1 and r['n_api_calls'] == 4   # 3 calls for A, 1 for B


def test_refusal_is_retried_with_cost():
    refusal = RefusalError('declined', Reply('', 'A', 'fake', 50, 0, 0.0005))
    r = run(Scripted('A', [refusal, 1]), Scripted('B', [1]))
    assert r['n_api_calls'] == 3 and r['cost_usd'] == pytest.approx(0.0025)


def test_gives_up_after_three_bad_answers():
    with pytest.raises(discussion.NoValidTurnError) as e:
        run(Scripted('A', ['x', 'y', 'z']), Scripted('B', [1]))
    assert e.value.n_api_calls == 3


def test_unknown_price_makes_cost_none():
    r = run(Scripted('A', [1], cost=None), Scripted('B', [1]))
    assert r['cost_usd'] is None


def test_all_prompt_files_render():
    for name in (P.INITIAL_PROMPT, P.TURN_PROMPT, P.ADJUDICATOR_PROMPT):
        system, user = P.render(P.load(name), 13, 'An excerpt with [sdg] inside.', annotator_id='A',
                                turns=[{'annotator': 'B', 'round': 0, 'label': 1, 'justification': 'j [text]'}])
        assert system.startswith('ROLE') and user.startswith('TASK')
        assert 'An excerpt with [sdg] inside.' in user           # excerpt left untouched
        assert '[sdg_name]' not in system + user and 'Climate Action' in user
