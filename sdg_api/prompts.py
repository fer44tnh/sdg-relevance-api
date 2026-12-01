"""Build the judge prompt for one excerpt and split it into instructions / input."""

from .config import PROMPT_FILE, PROMPTS_DIR, SDG_DESCRIPTIONS

JUDGE_TEMPLATE = (PROMPTS_DIR / PROMPT_FILE).read_text(encoding='utf-8')
assert JUDGE_TEMPLATE.count('TASK') == 1, 'template must contain exactly one "TASK" marker'


def render_judge_v3(sdg, text):
    """Fill the template's placeholders for one SDG and one excerpt."""
    entry = SDG_DESCRIPTIONS[str(sdg)]
    rendered = (JUDGE_TEMPLATE
                .replace('[sdg_name]', entry['name'])
                .replace('[sdg_definition]', entry['description'].rstrip('.'))
                .replace('[sdg]', str(sdg))
                .replace('[text]', text))       # the excerpt goes in last, so nothing inside it gets replaced
    for token in ('[sdg]', '[sdg_name]', '[sdg_definition]', '[text]'):
        assert token not in rendered, token
    return rendered


def split_instructions_input(rendered_prompt):
    """Split at the template's TASK marker: before -> system instructions, after -> user input.

    Splits at the FIRST 'TASK' only. The template's marker comes before the excerpt,
    so an excerpt that itself contains 'TASK' (e.g. 'TASK FORCE ON CLIMATE-RELATED...')
    no longer breaks the split.
    """
    before, after = rendered_prompt.split('TASK', 1)
    return before, 'TASK' + after
