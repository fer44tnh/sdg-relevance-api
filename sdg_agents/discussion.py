"""The agentic judge: two LLM annotators from different providers deliberate, a third model adjudicates.

    result = discuss(text, sdg, agent_a, agent_b, adjudicator)

Flow (defaults; see max_rounds):
  round 0   A and B judge independently (neither sees the other).  Agree -> done.
  round 1   A responds to the transcript, then B responds (seeing A's new turn).  Agree -> done.
  round 2   the same again.  Agree -> done.
  then      the adjudicator decides from the full transcript.

Agents are any callables chat(system, messages) -> llm.Reply (see llm.py), so tests use fakes.
Every turn is returned with its label, justification, tokens and cost: nothing is hidden.
"""

import json
import re

from . import prompts as P
from .llm import RefusalError

MAX_ATTEMPTS = 3


class NoValidTurnError(RuntimeError):
    """A model gave no usable {"label", "justification"} after MAX_ATTEMPTS. Carries what was spent."""

    def __init__(self, message, turns, cost_usd, n_api_calls):
        super().__init__(message)
        self.turns = turns
        self.cost_usd = cost_usd
        self.n_api_calls = n_api_calls


def parse_turn(text):
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip())   # tolerate ```json fences
    d = json.loads(cleaned)
    if d.get('label') not in (0, 1):
        raise ValueError(f'no usable label in {text!r}')
    return d['label'], str(d.get('justification', '')).strip()


class _Ledger:
    """Counts calls and cost across the whole discussion, failed attempts included."""

    def __init__(self):
        self.n_calls, self.cost, self.cost_known = 0, 0.0, True

    def add(self, reply):
        self.n_calls += 1
        if reply.cost_usd is None:
            self.cost_known = False
        else:
            self.cost += reply.cost_usd


def _ask(chat, template, sdg, text, annotator, rnd, turns, ledger):
    system, user = P.render(template, sdg, text, annotator_id=annotator if annotator in ('A', 'B') else None,
                            turns=turns)
    problem = None
    for _ in range(MAX_ATTEMPTS):
        try:
            reply = chat(system, [{'role': 'user', 'content': user}])
        except RefusalError as exc:
            ledger.add(exc.reply)
            problem = str(exc)
            continue
        ledger.add(reply)
        try:
            label, justification = parse_turn(reply.text)
        except ValueError as exc:            # includes json.JSONDecodeError
            problem = str(exc)
            continue
        return {'annotator': annotator, 'round': rnd, 'label': label, 'justification': justification,
                'model': reply.model, 'input_tokens': reply.input_tokens, 'output_tokens': reply.output_tokens,
                'cost_usd': reply.cost_usd}
    raise NoValidTurnError(f'{annotator} (round {rnd}) gave no valid answer after {MAX_ATTEMPTS} attempts; '
                           f'last problem: {problem}', turns, ledger.cost, ledger.n_calls)


def discuss(text, sdg, agent_a, agent_b, adjudicator, max_rounds=2,
            initial_prompt=P.INITIAL_PROMPT, turn_prompt=P.TURN_PROMPT, adjudicator_prompt=P.ADJUDICATOR_PROMPT):
    initial_t, turn_t, adj_t = P.load(initial_prompt), P.load(turn_prompt), P.load(adjudicator_prompt)
    ledger, turns = _Ledger(), []

    # round 0: independent judgements (each sees no transcript)
    a0 = _ask(agent_a, initial_t, sdg, text, 'A', 0, [], ledger)
    b0 = _ask(agent_b, initial_t, sdg, text, 'B', 0, [], ledger)
    turns += [a0, b0]
    last = {'A': a0, 'B': b0}

    decided_by, rounds_used = None, 0
    if a0['label'] == b0['label']:
        decided_by = 'agreement'
    else:
        for rnd in range(1, max_rounds + 1):
            rounds_used = rnd
            for who, chat in (('A', agent_a), ('B', agent_b)):
                t = _ask(chat, turn_t, sdg, text, who, rnd, list(turns), ledger)
                turns.append(t)
                last[who] = t
            if last['A']['label'] == last['B']['label']:
                decided_by = 'agreement'
                break

    if decided_by == 'agreement':
        label = last['A']['label']
    else:
        adj = _ask(adjudicator, adj_t, sdg, text, 'adjudicator', rounds_used, list(turns), ledger)
        turns.append(adj)
        label, decided_by = adj['label'], 'adjudicator'

    changed = {who: last[who]['label'] != first['label'] for who, first in (('A', a0), ('B', b0))}
    if a0['label'] == b0['label']:
        gave_way = 'no disagreement'
    elif decided_by == 'adjudicator':
        gave_way = 'nobody (adjudicated)'
    else:
        gave_way = '+'.join(w for w in ('A', 'B') if changed[w])   # 'A' or 'B'; 'A+B' if both swapped
    return {
        'label': label,
        'decided_by': decided_by,                 # 'agreement' or 'adjudicator'
        'rounds_used': rounds_used,               # 0 = agreed straight away
        'initial_labels': {'A': a0['label'], 'B': b0['label']},
        'final_labels': {'A': last['A']['label'], 'B': last['B']['label']},
        'changed_mind': changed,
        'gave_way': gave_way,
        'models': {'A': a0['model'], 'B': b0['model'],
                   'adjudicator': turns[-1]['model'] if decided_by == 'adjudicator' else None},
        'n_api_calls': ledger.n_calls,
        'cost_usd': round(ledger.cost, 8) if ledger.cost_known else None,
        'turns': turns,
    }
