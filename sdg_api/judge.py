"""Core logic: one OpenAI call per excerpt, a parsed 0/1 label, and the cost of the call(s).

This file knows nothing about HTTP. The API (api.py) and any batch script both call classify().
"""

import json
import re
import time

from openai import RateLimitError

from .config import MODEL, PROMPT_FILE, SDG_DESCRIPTIONS, get_client
from .prompts import render_judge_v3, split_instructions_input

# GPT-4.1 list prices in USD per 1M tokens. Check OpenAI's pricing page and edit if they change.
PRICING_PER_1M = {'input': 2.00, 'cached_input': 0.50, 'output': 8.00}

MAX_ATTEMPTS = 3


def usage_to_dict(usage):
    details = getattr(usage, 'input_tokens_details', None)
    cached = (getattr(details, 'cached_tokens', 0) or 0) if details is not None else 0
    return {'input_tokens': usage.input_tokens, 'cached_input_tokens': cached, 'output_tokens': usage.output_tokens}


def compute_cost(u):
    uncached = u['input_tokens'] - u['cached_input_tokens']
    return (uncached * PRICING_PER_1M['input']
            + u['cached_input_tokens'] * PRICING_PER_1M['cached_input']
            + u['output_tokens'] * PRICING_PER_1M['output']) / 1_000_000


class NoValidLabelError(RuntimeError):
    """No usable {"label": 0|1} after MAX_ATTEMPTS. Carries what was spent, so cost is never hidden."""

    def __init__(self, message, raw_response, usage, cost_usd, n_api_calls):
        super().__init__(message)
        self.raw_response = raw_response
        self.usage = usage
        self.cost_usd = cost_usd
        self.n_api_calls = n_api_calls


def parse_label(text):
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())  # tolerate ```json fences
    label = json.loads(cleaned).get('label')
    if label not in (0, 1):
        raise ValueError(f'no usable label in {text!r}')
    return label


def classify(text, sdg, client=None):
    """Judge whether `text` is relevant to SDG `sdg`. Pass `client` to use a different
    (e.g. fake) client; by default the real OpenAI client from config is used."""
    client = client or get_client()
    instructions, input_text = split_instructions_input(render_judge_v3(sdg, text))
    total = {'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0}
    n_calls = 0
    raw, last_problem = None, None

    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.responses.create(model=MODEL, instructions=instructions, input=input_text)
        except RateLimitError:
            last_problem = 'rate limited'
            time.sleep(min(2 * (attempt + 1), 20))
            continue
        n_calls += 1
        if response.usage is not None:
            for k, v in usage_to_dict(response.usage).items():
                total[k] += v
        raw = response.output_text
        try:
            label = parse_label(raw)
        except ValueError as exc:  # includes json.JSONDecodeError
            last_problem = str(exc)
            continue
        return {
            'sdg': sdg,
            'sdg_name': SDG_DESCRIPTIONS[str(sdg)]['name'],
            'label': label,
            'decision': 'relevant' if label == 1 else 'not relevant',
            'raw_response': raw,
            'model': MODEL,
            'prompt': PROMPT_FILE,
            'n_api_calls': n_calls,
            'usage': total,
            'cost_usd': round(compute_cost(total), 8),
        }

    raise NoValidLabelError(f'No valid label after {MAX_ATTEMPTS} attempts; last problem: {last_problem}',
                            raw, total, round(compute_cost(total), 8), n_calls)
