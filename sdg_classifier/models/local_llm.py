"""Model E (optional): a small local LLM served by Ollama, asked for its top-3 SDGs. Free, CPU, no paid API.

    build_messages      - prompts/multiclass/top3_v1.txt (ROLE / TASK / FORMAT / OUTPUT) -> system + user message
    ask                 - one chat call: temperature 0, format='json', fixed seed
    parse_top3          - robust parsing -> (ranked list of SDGs, status 'valid' / 'partial' / 'invalid')
    rank_scores         - (n, 15) scores: 1.0 / 0.5 / 0.33 for ranks 1-3, 0 elsewhere. They are ranks, NOT
                          probabilities, so calibration does not apply. An invalid answer is an all-zero
                          row, which evaluate.py counts as "no answer": wrong for top-1 and top-3
    run                 - resumable loop: one line per excerpt appended to results/part2/llm_raw.jsonl
    sample_subset       - the 300 test excerpts (20 per SDG, seed 42) saved as results/part2/llm_subset_ids.csv

The `ollama` client (requirements-ml.txt) is imported only in get_client, and always talks to this machine
(127.0.0.1), so excerpts are never sent to another host. The Ollama app is a separate install.
"""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sdg_classifier.evaluate import N_CLASSES, RESULTS_DIR, SDGS
from sdg_classifier.models.setfit_model import sample_few_shot

REPO = Path(__file__).resolve().parents[2]
PROMPT_PATH = REPO / 'prompts' / 'multiclass' / 'top3_v1.txt'
DESCRIPTIONS_PATH = REPO / 'prompts' / 'sdg_description.json'
RAW_PATH = RESULTS_DIR / 'llm_raw.jsonl'
SUBSET_PATH = RESULTS_DIR / 'llm_subset_ids.csv'

MODEL = 'llama3.2:3b'
HOST = 'http://127.0.0.1:11434'
SEED = 42
N_PER_SDG = 20  # 20 x 15 SDGs = 300 excerpts
# num_predict stops a runaway answer ({"top3": [..]} needs ~20 tokens); num_ctx fits prompt + longest excerpt
OPTIONS = {'temperature': 0, 'seed': SEED, 'num_predict': 64, 'num_ctx': 2048}
RANK_SCORES = (1.0, 0.5, 0.33)
REDACT_WORDS = 6  # an output repeating this many consecutive words of the excerpt is not stored


# ---------------------------------------------------------------- subset

def sample_subset(test, n_per_sdg=N_PER_SDG, seed=SEED):
    """n_per_sdg test rows per SDG, in shuffled order (so a pilot on the first rows mixes SDGs)."""
    return sample_few_shot(test, n_per_sdg, seed=seed).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_or_create_subset(test, path=SUBSET_PATH):
    """Rows of `test` for the saved subset IDs; samples and saves them (IDs only) on first use."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        sample_subset(test)[['text_id']].to_csv(path, index=False)
    ids = pd.read_csv(path, dtype={'text_id': str})['text_id']
    return test.set_index('text_id').loc[ids].reset_index()


# ---------------------------------------------------------------- prompt

def build_messages(text, template=None):
    """System message = ROLE part, user message = TASK onwards. The excerpt goes in last, so nothing inside
    it is treated as a placeholder; the split uses the template's TASK, never one inside the excerpt."""
    template = template if template is not None else PROMPT_PATH.read_text(encoding='utf-8')
    d = json.loads(DESCRIPTIONS_PATH.read_text(encoding='utf-8'))
    sdg_list = '\n'.join(f"SDG {k} - {d[str(k)]['name']}: {d[str(k)]['description']}" for k in SDGS)
    role, task = template.replace('[sdg_list]', sdg_list).split('TASK', 1)
    return [{'role': 'system', 'content': role.strip()},
            {'role': 'user', 'content': ('TASK' + task).replace('[text]', str(text)).strip()}]


def run_key(model=MODEL, options=None):
    """Identifies model + prompt + settings, so answers from different settings are never mixed."""
    payload = json.dumps([model, options or OPTIONS, build_messages('')], sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]


# ---------------------------------------------------------------- client

def get_client():
    from ollama import Client
    return Client(host=HOST)


def ask(client, text, model=MODEL, options=None):
    """Raw text of one answer. Connection errors are raised, not recorded, so a rerun retries them."""
    response = client.chat(model=model, messages=build_messages(text), format='json',
                           options=dict(options or OPTIONS), stream=False)
    return response['message']['content'] or ''


# ---------------------------------------------------------------- parsing

def _to_sdg(x):
    """13, 13.0, '13', 'SDG 13', {'sdg': 13} -> 13; anything else or outside 1-15 -> None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, dict):
        values = [_to_sdg(v) for v in x.values() if not isinstance(v, dict)]
        values = [v for v in values if v is not None]
        return values[0] if len(values) == 1 else None
    if isinstance(x, float) and not x.is_integer():
        return None
    if isinstance(x, (int, float)):
        k = int(x)
    elif isinstance(x, str):
        m = re.fullmatch(r'\s*(?:SDG|Goal)?\s*[-#:]?\s*(\d{1,2})\b(?![.\d]).*', x, flags=re.I | re.S)
        if not m:
            return None
        k = int(m.group(1))
    else:
        return None
    return k if k in SDGS else None


def _extract_items(raw):
    """(items, clean): the top3 list, and whether it came from a complete JSON object."""
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip())
    candidates = [(cleaned, True)]
    m = re.search(r'\{.*\}', cleaned, flags=re.S)
    if m and m.group(0) != cleaned:
        candidates.append((m.group(0), False))  # JSON surrounded by other text
    for s, clean in candidates:
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('top3'), list):
            return obj['top3'], clean
        return None, False  # valid JSON, but not the object we asked for
    m = re.search(r'"top3"\s*:\s*\[([^\]]*)', cleaned)  # cut-off JSON: keep only the complete items
    if m:
        body = m.group(1)
        parts = body.split(',')
        if not cleaned[m.end():].startswith(']'):
            parts = parts[:-1]                       # the last item may be truncated ("1" of "13")
        return [p.strip().strip('"\'') for p in parts], False
    return None, False


def parse_top3(raw):
    """(ranked, status).
    'valid'   - a JSON object with exactly three different SDGs in 1-15
    'partial' - the FIRST item is a usable SDG but the rest is not as asked (fewer/more items, duplicates,
                out-of-range numbers, extra text, cut-off JSON); unusable items are dropped, ranks kept
    'invalid' - no usable first item: no answer at all. Later items are never promoted to rank 1
    ranked is a list of up to 3 entries (SDG or None for an unusable rank); [] when invalid."""
    items, clean = _extract_items(raw or '')
    if not items:
        return [], 'invalid'
    ranked, seen = [], set()
    for x in items[:3]:
        k = _to_sdg(x)
        ranked.append(k if k is not None and k not in seen else None)
        seen.add(k)
    if ranked[0] is None:
        return [], 'invalid'
    ok = clean and len(items) == 3 and None not in ranked
    return ranked, 'valid' if ok else 'partial'


def rank_scores(rankings):
    """(n, 15) array: RANK_SCORES for ranks 1-3, 0 elsewhere (all zeros = no answer)."""
    out = np.zeros((len(rankings), N_CLASSES))
    for i, ranked in enumerate(rankings):
        for k, s in zip(ranked, RANK_SCORES):
            if k is not None:
                out[i, k - 1] = s
    return out


# ---------------------------------------------------------------- resumable run

def repeats_excerpt(raw, text, n=REDACT_WORDS):
    """True if raw contains n consecutive words of the excerpt (results/ must never hold excerpt text)."""
    words, hay = re.findall(r'\w+', text.lower()), ' '.join(re.findall(r'\w+', raw.lower()))
    return any(f" {' '.join(words[i:i + n])} " in f' {hay} ' for i in range(len(words) - n + 1))


def load_raw(path=RAW_PATH):
    """Records already written, in order. A cut-off line (crash while writing) is ignored."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and 'text_id' in rec:
            records.append(rec)
    return records


def run(subset, client, path=RAW_PATH, model=MODEL, options=None, limit=None, progress=None):
    """Ask for every subset row not yet in `path` (at most `limit` new ones). Returns the new records."""
    path, key = Path(path), run_key(model, options)
    done = load_raw(path)
    if any(r.get('run_key') != key for r in done):
        raise ValueError(f'{path} holds answers from another model, prompt or settings: move it away first')
    done_ids = {r['text_id'] for r in done}
    todo = subset[~subset['text_id'].isin(done_ids)]
    if limit is not None:
        todo = todo.head(limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = []
    with open(path, 'a+', encoding='utf-8', newline='\n') as f:
        f.seek(0)
        content = f.read()
        if content and not content.endswith('\n'):
            f.write('\n')  # previous run stopped in the middle of a line
        for row in todo.itertuples():
            t0 = time.perf_counter()
            raw = ask(client, row.text, model, options)
            seconds = time.perf_counter() - t0
            ranked, status = parse_top3(raw)
            stored = '[redacted: the output repeated excerpt text]' if repeats_excerpt(raw, row.text) else raw
            rec = {'text_id': row.text_id, 'raw': stored, 'parsed': ranked, 'status': status,
                   'seconds': round(seconds, 3), 'model': model, 'run_key': key}
            f.write(json.dumps(rec) + '\n')
            f.flush()
            new.append(rec)
            if progress:
                progress(len(new), len(todo), rec)
    return new


def status_counts(records):
    n = len(records)
    counts = {s: sum(r['status'] == s for r in records) for s in ('valid', 'partial', 'invalid')}
    return {'n': n, **counts, 'invalid_rate': counts['invalid'] / n if n else None,
            'not_fully_valid_rate': (n - counts['valid']) / n if n else None}


def predict_top3(text, client=None, model=MODEL):
    """[(sdg, rank_score), ...] best first. Scores are rank-based, not probabilities. [] if no valid answer."""
    ranked, _ = parse_top3(ask(client or get_client(), text, model))
    return [(k, s) for k, s in zip(ranked, RANK_SCORES) if k is not None]
