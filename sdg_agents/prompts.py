"""Fill the discussion prompt templates. Placeholders: [sdg], [sdg_name], [sdg_definition],
[annotator_id], [prior discussion], [text].

All placeholders are replaced in one pass, so a bracketed token inside the excerpt or inside
model-written text (the prior discussion) is never replaced by mistake.
"""

import re

from sdg_api.config import PROMPTS_DIR, SDG_DESCRIPTIONS

DISCUSSION_DIR = PROMPTS_DIR / 'discussion'
INITIAL_PROMPT = 'DRAFT_initial_v1.txt'
TURN_PROMPT = 'exp_disc_no_desc_v5.txt'          # Fernando's PhD deliberation prompt, unchanged
ADJUDICATOR_PROMPT = 'DRAFT_adjudicator_v1.txt'


def load(name):
    return (DISCUSSION_DIR / name).read_text(encoding='utf-8')


def format_turns(turns):
    """The transcript as the prompts show it: one block per turn, tagged [Annotator X, round N]."""
    if not turns:
        return '(none)'
    return '\n\n'.join(f"[Annotator {t['annotator']}, round {t['round']}] label = {t['label']}. "
                       f"{t['justification']}" for t in turns)


def render(template, sdg, text, annotator_id=None, turns=None):
    """Fill one template and split it at the first 'TASK' into (system, user) messages."""
    entry = SDG_DESCRIPTIONS[str(sdg)]
    values = {'sdg': str(sdg), 'sdg_name': entry['name'], 'sdg_definition': entry['description'].rstrip('.'),
              'text': text, 'prior discussion': format_turns(turns or [])}
    if annotator_id is not None:
        values['annotator_id'] = annotator_id

    def fill(m):
        if m.group(1) not in values:
            raise ValueError(f'no value for placeholder [{m.group(1)}]')
        return values[m.group(1)]

    out = re.sub(r'\[(sdg|sdg_name|sdg_definition|annotator_id|prior discussion|text)\]', fill, template)
    if 'TASK' not in out:
        raise ValueError('template must contain a "TASK" marker')
    system, user = out.split('TASK', 1)
    return system.strip(), 'TASK' + user
