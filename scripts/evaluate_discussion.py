"""Evaluate the agentic judge (Part 3) on the same excerpts as Part 1.

    # pilot: first 20 excerpts of the Part 1 sample, stop at $1
    python scripts/evaluate_discussion.py --data data/osdg-community-dataset-v21-09-30.csv \
        --agent-b <gemini model id> --price <gemini model id>=<in>,<out> --n 20 --max-cost 1

    # then all 200 (already-done excerpts are skipped)
    python scripts/evaluate_discussion.py ... --n 200 --max-cost 5

Defaults: A = GPT-4.1, B = must be given (Gemini), adjudicator = Claude Opus 5.5.
Keys come from .env: OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY.
Prices: models without a price in sdg_agents/llm.py need --price MODEL=IN,OUT (USD per 1M tokens),
so the budget cap can count them. Check each provider's pricing page.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sdg_agents import evaluate as ev, llm  # noqa: E402
from sdg_agents import prompts as P  # noqa: E402


def parse_price(s):
    model, _, nums = s.partition('=')
    i, o = (float(x) for x in nums.split(','))
    return model, (i, o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='path to the OSDG CSV (only the texts are read)')
    ap.add_argument('--n', type=int, default=200, help='first n excerpts of the Part 1 sample (default 200)')
    ap.add_argument('--max-cost', type=float, default=1.0, help='stop when this many USD are spent (default 1.0)')
    ap.add_argument('--max-rounds', type=int, default=2, help='deliberation rounds before adjudication (default 2)')
    ap.add_argument('--agent-a', default='gpt-4.1-2025-04-14')
    ap.add_argument('--agent-b', required=True, help='e.g. your Gemini model id')
    ap.add_argument('--adjudicator', default='claude-opus-5-5')
    ap.add_argument('--price', action='append', default=[], type=parse_price, metavar='MODEL=IN,OUT',
                    help='USD per 1M input,output tokens for a model missing from llm.PRICES_PER_1M')
    ap.add_argument('--tag', default=None, help='name for the output files (default: built from the models)')
    args = ap.parse_args(argv)

    llm.PRICES_PER_1M.update(dict(args.price))
    models = {'A': args.agent_a, 'B': args.agent_b, 'adjudicator': args.adjudicator}
    unpriced = [m for m in models.values() if m not in llm.PRICES_PER_1M]
    if unpriced:
        sys.exit(f'No price for {unpriced}: pass --price MODEL=IN,OUT so the budget cap can count them.')

    llm.load_keys()
    agents = {k: llm.make_chat(m) for k, m in models.items()}
    tag = args.tag or f"disc_{args.agent_a}__{args.agent_b}__{args.adjudicator}".replace('.', '-')
    sample = ev.load_sample(args.data, n=args.n)
    print(f'{len(sample)} excerpts, {sample["human_label"].mean():.0%} accepted by humans; models {models}')

    preds_path = ev.run(sample, agents, ev.OUT_DIR, tag, max_cost=args.max_cost, max_rounds=args.max_rounds)
    import pandas as pd
    m = ev.report(sample, pd.read_csv(preds_path), models)
    m.update(prompts={'initial': P.INITIAL_PROMPT, 'turn': P.TURN_PROMPT, 'adjudicator': P.ADJUDICATOR_PROMPT},
             max_rounds=args.max_rounds)
    (ev.OUT_DIR / f'{tag}_metrics.json').write_text(json.dumps(m, indent=2))
    ev.print_summary(m)


if __name__ == '__main__':
    main()
