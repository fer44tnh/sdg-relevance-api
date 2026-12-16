"""One chat interface over three providers, so the discussion code never depends on a vendor SDK.

    chat = make_chat('gpt-4.1-2025-04-14')            # or 'gemini-...', 'claude-...'
    reply = chat(system='You are ...', messages=[{'role': 'user', 'content': '...'}])
    reply.text, reply.input_tokens, reply.output_tokens, reply.cost_usd

Messages use roles 'user' and 'assistant'; each adapter translates them to its provider's format.
Keys are read by each SDK from the environment (or .env): OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY),
ANTHROPIC_API_KEY (or an `ant auth login` profile). Only the providers you actually use need a key.
"""

import os
from dataclasses import dataclass
from typing import Optional

# USD per 1M tokens (input, output). Check each provider's pricing page before a run and edit if they changed.
# A model missing here still runs, but its cost is reported as None and the budget cap cannot count it.
PRICES_PER_1M = {
    'gpt-4.1-2025-04-14': (2.00, 8.00),
    'claude-opus-5-5': (4.00, 20.00),
    'claude-sonnet-5-5': (2.00, 10.00),
    'claude-haiku-5-5': (0.10, 0.50),
}


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int       # includes reasoning/thinking tokens, which providers bill as output
    cost_usd: Optional[float]


class RefusalError(RuntimeError):
    """The provider declined to answer (e.g. a safety refusal). Carries the cost already spent."""

    def __init__(self, message, reply):
        super().__init__(message)
        self.reply = reply


def cost(model, input_tokens, output_tokens):
    price = PRICES_PER_1M.get(model)
    if price is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)


def _check_messages(messages):
    if not messages or messages[0]['role'] != 'user':
        raise ValueError('messages must start with a user message')
    for m in messages:
        if m['role'] not in ('user', 'assistant'):
            raise ValueError(f"unknown role {m['role']!r}; use 'user' or 'assistant'")


class OpenAIChat:
    provider = 'openai'

    def __init__(self, model, client=None):
        self.model = model
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.client = client

    def __call__(self, system, messages):
        _check_messages(messages)
        r = self.client.responses.create(model=self.model, instructions=system,
                                         input=[{'role': m['role'], 'content': m['content']} for m in messages])
        u = r.usage
        return Reply(r.output_text, self.model, self.provider, u.input_tokens, u.output_tokens,
                     cost(self.model, u.input_tokens, u.output_tokens))


class GeminiChat:
    provider = 'gemini'

    def __init__(self, model, client=None, thinking_level=None):
        """thinking_level: None keeps the model's default; otherwise e.g. 'low' or 'high'."""
        self.model = model
        self.thinking_level = thinking_level
        if client is None:
            from google import genai
            client = genai.Client()
        self.client = client

    def __call__(self, system, messages):
        from google.genai import types

        _check_messages(messages)
        contents = [types.Content(role='model' if m['role'] == 'assistant' else 'user',
                                  parts=[types.Part(text=m['content'])]) for m in messages]
        config = types.GenerateContentConfig(system_instruction=system)
        if self.thinking_level:
            config.thinking_config = types.ThinkingConfig(thinking_level=self.thinking_level)
        r = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        u = r.usage_metadata
        n_in = u.prompt_token_count or 0
        n_out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        text = r.text
        reply = Reply(text or '', self.model, self.provider, n_in, n_out, cost(self.model, n_in, n_out))
        if text is None:
            raise RefusalError(f'{self.model} returned no text', reply)
        return reply


class ClaudeChat:
    provider = 'anthropic'

    def __init__(self, model, client=None, effort=None, max_tokens=16000):
        """effort: None keeps the model's default; otherwise 'low', 'medium', 'high', 'xhigh' or 'max'.
        Current Claude models think adaptively; effort is the setting that controls how much."""
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client

    def __call__(self, system, messages):
        _check_messages(messages)
        kwargs = {}
        if self.effort:
            kwargs['output_config'] = {'effort': self.effort}
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                        messages=[{'role': m['role'], 'content': m['content']} for m in messages],
                                        **kwargs)
        text = ''.join(b.text for b in r.content if b.type == 'text')
        reply = Reply(text, self.model, self.provider, r.usage.input_tokens, r.usage.output_tokens,
                      cost(self.model, r.usage.input_tokens, r.usage.output_tokens))
        if r.stop_reason == 'refusal':
            raise RefusalError(f'{self.model} declined to answer', reply)
        return reply


def make_chat(model, **options):
    """Pick the adapter from the model name. `options` go to the adapter (e.g. effort, thinking_level)."""
    if model.startswith(('gpt-', 'o1', 'o3', 'o4')):
        return OpenAIChat(model, **options)
    if model.startswith('gemini-'):
        return GeminiChat(model, **options)
    if model.startswith('claude-'):
        return ClaudeChat(model, **options)
    raise ValueError(f'unknown provider for model {model!r}')


def load_keys(env_file=None):
    """Load API keys from the repo's .env into the environment, without overriding ones already set."""
    from dotenv import load_dotenv
    from sdg_api.config import REPO_ROOT
    load_dotenv(env_file or os.path.join(REPO_ROOT, '.env'), override=False)
