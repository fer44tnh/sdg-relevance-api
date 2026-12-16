"""The multi-provider chat layer, with fake SDK clients: no key, no network, no cost."""

from types import SimpleNamespace as NS

import pytest

from sdg_agents import llm

MSGS = [{'role': 'user', 'content': 'Q1'}, {'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'Q2'}]


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.responses = self

    def create(self, **kw):
        self.calls.append(kw)
        return NS(output_text='{"label": 1}', usage=NS(input_tokens=1000, output_tokens=10))


class FakeGemini:
    def __init__(self, text='{"label": 0}'):
        self.calls, self.text = [], text
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        return NS(text=self.text, usage_metadata=NS(prompt_token_count=800, candidates_token_count=20,
                                                     thoughts_token_count=100))


class FakeClaude:
    def __init__(self, stop_reason='end_turn'):
        self.calls, self.stop_reason = [], stop_reason
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        content = [NS(type='thinking', thinking=''), NS(type='text', text='{"label": 1}')]
        return NS(content=content, stop_reason=self.stop_reason, usage=NS(input_tokens=500, output_tokens=200))


def test_openai_adapter_passes_roles_and_counts_cost():
    fake = FakeOpenAI()
    r = llm.OpenAIChat('gpt-4.1-2025-04-14', client=fake)('SYS', MSGS)
    assert fake.calls[0]['instructions'] == 'SYS'
    assert [m['role'] for m in fake.calls[0]['input']] == ['user', 'assistant', 'user']
    assert (r.text, r.provider, r.input_tokens, r.output_tokens) == ('{"label": 1}', 'openai', 1000, 10)
    assert r.cost_usd == pytest.approx((1000 * 2 + 10 * 8) / 1e6)


def test_gemini_adapter_maps_assistant_to_model_and_bills_thinking():
    fake = FakeGemini()
    r = llm.GeminiChat('gemini-test', client=fake, thinking_level='low')('SYS', MSGS)
    call = fake.calls[0]
    assert [c.role for c in call['contents']] == ['user', 'model', 'user']
    assert call['config'].system_instruction == 'SYS'
    assert call['config'].thinking_config.thinking_level is not None
    assert (r.input_tokens, r.output_tokens) == (800, 120)    # thoughts count as output
    assert r.cost_usd is None                                  # no price set for this model


def test_gemini_without_text_raises_refusal_with_cost():
    with pytest.raises(llm.RefusalError) as e:
        llm.GeminiChat('gemini-test', client=FakeGemini(text=None))('SYS', MSGS)
    assert e.value.reply.input_tokens == 800


def test_claude_adapter_reads_text_blocks_and_effort():
    fake = FakeClaude()
    r = llm.ClaudeChat('claude-sonnet-5-5', client=fake, effort='low')('SYS', MSGS)
    call = fake.calls[0]
    assert call['system'] == 'SYS' and call['output_config'] == {'effort': 'low'}
    assert 'thinking' not in call                              # adaptive thinking is the model's default
    assert r.text == '{"label": 1}'
    assert r.cost_usd == pytest.approx((500 * 2 + 200 * 10) / 1e6)


def test_claude_refusal_raises():
    with pytest.raises(llm.RefusalError):
        llm.ClaudeChat('claude-sonnet-5-5', client=FakeClaude(stop_reason='refusal'))('SYS', MSGS)


@pytest.mark.parametrize('bad', [[], [{'role': 'assistant', 'content': 'x'}], [{'role': 'system', 'content': 'x'}]])
def test_messages_are_checked(bad):
    with pytest.raises(ValueError):
        llm.OpenAIChat('gpt-4.1-2025-04-14', client=FakeOpenAI())('SYS', bad)


def test_make_chat_picks_the_provider():
    assert isinstance(llm.make_chat('gpt-4.1-2025-04-14', client=FakeOpenAI()), llm.OpenAIChat)
    assert isinstance(llm.make_chat('gemini-x', client=FakeGemini()), llm.GeminiChat)
    assert isinstance(llm.make_chat('claude-sonnet-5-5', client=FakeClaude()), llm.ClaudeChat)
    with pytest.raises(ValueError):
        llm.make_chat('llama-3')
