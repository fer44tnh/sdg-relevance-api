# SDG relevance API

A small API that uses an LLM as a judge: given a text excerpt and a UN Sustainable Development Goal (SDG), it decides whether the excerpt is relevant to that goal, and reports the token usage and cost of the decision.

It comes from my PhD research on human vs. LLM annotation of sustainability texts. The task mirrors the one human volunteers performed for the [OSDG Community Dataset](https://doi.org/10.5281/zenodo.5550238): read an excerpt, look at the SDG it was assigned to, and say whether it fits. Because the LLM answers the same yes/no question as the humans, its decisions can be compared directly with theirs.

> **This repository is an example, not a hosted service.** Nothing runs online. To try it, you run it on your own machine with your own OpenAI key.

## Example

**Request:** `POST /classify`

```json
{
  "text": "The integrated model and all businesses are fully mobilised and committed to supporting clients in the transition towards a sustainable and low-carbon economy through, in particular, the Low-Carbon Transition Group, an organisation of 200 professionals dedicated to supporting clients in accelerating their transition.",
  "sdg": 13
}
```

**Response** (recorded 1 Dec 2026):

```json
{
  "sdg": 13,
  "sdg_name": "Climate Action",
  "label": 1,
  "decision": "relevant",
  "raw_response": "{\"label\": 1}",
  "model": "gpt-4.1-2025-04-14",
  "prompt": "judge/no_exp_no_desc_v3.txt",
  "n_api_calls": 1,
  "usage": {"input_tokens": 237, "cached_input_tokens": 0, "output_tokens": 7},
  "cost_usd": 0.00053
}
```

**Cost:** measured at $0.00066 per excerpt on average with GPT-4.1 ($0.13 for the 200-excerpt evaluation), so about $21 for the full dataset (32,120 excerpts).

## How it works

```
caller (notebook, script, web page)
   │  POST /classify {"text", "sdg"}
   ▼
sdg_api/api.py      FastAPI: validates input, maps errors to HTTP status codes
   │
   ▼
sdg_api/judge.py    builds the prompt, calls OpenAI, parses {"label": 0|1}, computes cost
   │
   ▼
sdg_api/prompts.py  fills the prompt template and splits it into system instructions / user input
```

| Endpoint | What it does | OpenAI call? |
|---|---|---|
| `GET /health` | Checks the server is up; returns model, prompt version and valid SDGs | No |
| `POST /classify` | Judges one excerpt against one SDG | Yes, 1 (more only on retry) |

**Errors**

| Status | When |
|---|---|
| 422 | SDG outside 1–15, or empty / blank text. Rejected before any OpenAI call. |
| 502 | The model gave no valid `{"label": 0\|1}` after 3 attempts (the response includes the raw answer and the cost already spent), or OpenAI returned an error. |

## Evaluation against human annotators

The judge is evaluated on a sample of OSDG excerpts by comparing its label with the human majority (more volunteers accepting than rejecting the assigned SDG; ties excluded).

### Results: 200 excerpts, GPT-4.1, prompt v3 (1 Dec 2026)

| Metric | Value |
|---|---|
| Accuracy vs. human majority | **77%** (95% CI 71–82%) |
| Cohen's kappa | **0.53** (moderate agreement) |
| Agrees when humans **accepted** the SDG | 94% (99 / 105) |
| Agrees when humans **rejected** the SDG | 58% (55 / 95) |
| Failed or unparseable answers | 0 / 200 |
| Cost | **$0.13** in total, $0.00066 per excerpt (about $21 for all 32,120) |

**Accuracy depends on how much the humans agreed among themselves:**

| Human agreement | n | LLM accuracy |
|---|---|---|
| Unanimous | 75 | **97%** |
| Clear majority (agreement ≥ 0.5) | 47 | 81% |
| Split (agreement < 0.5) | 78 | 55% |

**What this shows**

- **Where humans are unanimous, the LLM almost always agrees with them** (97%). This holds for rejections too: when every volunteer rejected the label, the LLM rejected it 94% of the time (15 / 16).
- **The LLM is more inclusive than the human majority.** It called 70% of excerpts relevant, against 53% for the humans. Most of the gap comes from excerpts that humans rejected by a narrow margin (e.g. 1 yes vs. 2 no): there, the LLM accepted the label 57% of the time. On these texts the "correct" answer is itself contested, so part of the disagreement is ambiguity in the task, not error by the model.
- **For an auditing use case**, the weak spot is catching wrong labels (58% overall). Improving that is the next step: a stricter relevance criterion in the prompt, examples of rejected excerpts, or a panel of judges.
- Per-SDG accuracy is in [`results/judge_metrics_200.json`](results/judge_metrics_200.json), but with 12–18 excerpts per SDG, differences between goals are within noise.

### Prompt comparison: does the wording matter?

Two more prompt variants were run on **the same 200 excerpts**, plus a panel (majority vote of the three prompts, no extra API calls):

| Variant | Role given to the model | Added guidance |
|---|---|---|
| **v3** ([prompt](prompts/judge/no_exp_no_desc_v3.txt)) | Data annotator and SDG expert | None: only asks whether the excerpt falls within the subject matter of the SDG |
| **relevance** ([prompt](prompts/judge/no_exp_no_desc_relevance.txt)) | Auditor with a sustainability-management background | Broad reading: judge what the text is about as a whole, including causes, drivers and outcomes of the condition the goal addresses. Do not reject because another SDG fits better, or because the text describes a situation or data rather than an action |
| **data verification** ([prompt](prompts/judge/no_exp_no_desc_data_verification.txt)) | Auditor with an accounting and audit background | Evidence-based reading: check which SDG terms actually appear, whether they are used in their proper sense or incidentally, how specific and how hedged they are, and whether the link can be traced to particular words |

Same model, settings, task statement and output format; only the role and the guidance differ. The prompt files are kept exactly as used, including minor typos.

| | v3 | relevance | data verification | panel (3 prompts) |
|---|---|---|---|---|
| Accuracy vs. human majority | 0.770 | 0.735 | **0.775** | 0.770 |
| Cohen's kappa | 0.531 | 0.455 | **0.543** | 0.531 |
| Agrees when humans accepted | 0.943 | **0.981** | 0.905 | 0.943 |
| Agrees when humans rejected | 0.579 | 0.463 | **0.632** | 0.579 |
| Excerpts called "relevant" (humans: 105) | 139 | 154 | 130 | 139 |
| Accuracy on split human votes (n = 78) | 0.551 | 0.462 | 0.590 | 0.551 |
| Cost for 200 excerpts | $0.13 | $0.19 | $0.17 | $0.49 |

**Are the differences real?** A paired test (exact McNemar) only uses the excerpts where two prompts disagree:

| Comparison | Excerpts that differ | Better / worse than v3 | p-value |
|---|---|---|---|
| data verification vs. v3 | 9 | 5 / 4 | 1.00 |
| relevance vs. v3 | 15 | 4 / 11 | 0.12 |

Neither difference is statistically significant with 200 excerpts.

**What this shows**

- **The results follow the guidance.** The prompt that asks for a broad reading accepts the most; the one that asks for textual evidence accepts the least.
- **The prompts are perfectly nested.** On all 200 excerpts, whenever the strictest prompt (data verification) says "relevant", v3 does too, and whenever v3 does, the most lenient prompt (relevance) does too. There is not a single exception. The wording does not change *which* excerpts the model finds more relevant; it only moves the **acceptance threshold**. A stricter prompt catches more wrong labels (63% vs. 46%) at the cost of rejecting more correct ones (91% vs. 98% agreement on accepted excerpts), and Cohen's kappa barely moves.
- **That is why the panel adds nothing.** With three nested judges, the majority vote is always the middle one, so the panel equals v3 on every excerpt while costing 3.7 times as much. A panel helps only when its members make *different* mistakes, for example different model families, not different wordings of the same model.
- **Where the prompts disagree:** 14 of the 24 excerpts on which they differ are split human votes. The wording matters most exactly where humans themselves disagree.
- **Implication:** to improve the judge, choose the threshold deliberately for the use case (strict for auditing, lenient for discovery) instead of searching for the "best" wording, ideally with a probability score per excerpt rather than a 0/1 answer. Selecting the best of several prompts on the same 200 excerpts would also overfit to this sample; a chosen prompt should be confirmed on fresh excerpts.

Results for each variant are in `results/` (`*_relevance`, `*_data_verification`, `*_panel`).

The sample is balanced by design (52% accepted by humans). OSDG as a whole has a higher share of accepted excerpts, so accuracy on a random sample would likely be higher, given how well the LLM agrees on accepted texts.

### Method

- **Balanced sample:** equal numbers per SDG, half accepted and half rejected by the humans. Most OSDG excerpts were accepted, so a random sample would say little about whether the LLM can reject a wrong label.
- **Metrics:** accuracy, Cohen's kappa, agreement separately on human-accepted and human-rejected excerpts, and accuracy by level of human agreement (unanimous, clear majority, split), since split human votes put a ceiling on any model.
- **Safe to run:** every answer is saved immediately (a rerun continues where it stopped), and a budget cap stops the run at $1 by default.

```bash
# put the OSDG CSV in data/ (not committed), and your key in .env
python scripts/evaluate_judge.py --data data/osdg-community-data.csv --n 200
```

Outputs in `results/`: the sample (text IDs and human votes), the LLM predictions with tokens and cost, and a metrics JSON. Excerpt texts are not stored in the repo.

## Design choices

- **Same task as the human annotators.** A binary relevance decision for one assigned SDG, so LLM and human labels are directly comparable.
- **Pinned model snapshot** (`gpt-4.1-2025-04-14`) and a **versioned prompt file**, both returned with every answer, so any result can be traced back and reproduced.
- **Cost is never hidden.** Every response reports tokens and cost in USD. Retries are summed into the total, and failed requests still report what they cost. Cached input tokens are tracked and priced at OpenAI's cached rate.
- **Strict output parsing.** The model must return `{"label": 0}` or `{"label": 1}`. Anything else triggers a retry (up to 3 calls in total), then a 502.
- **Input checked before spending.** Invalid requests are rejected with 422 before any paid call.
- **Prompt split into system and user messages** at a `TASK` marker in a single readable template, so the role and rules go in the system message and the specific excerpt in the user message.
- **Tests without a key.** The test suite uses a fake OpenAI client, so it runs for free on every push (GitHub Actions).

## Run it locally

Requires Python 3.10+ and your own OpenAI API key.

```bash
git clone https://github.com/fer44tnh/sdg-relevance-api.git
cd sdg-relevance-api
pip install -r requirements.txt

cp .env.example .env        # then put your own key in .env (never committed)
uvicorn sdg_api.api:app --reload
```

Open http://127.0.0.1:8000/docs to try the endpoints in the browser, or see [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

From Python:

```python
import requests
r = requests.post("http://127.0.0.1:8000/classify",
                  json={"text": "Access to clean drinking water in rural villages", "sdg": 6})
print(r.json()["decision"], r.json()["cost_usd"])
```

## Tests

```bash
pytest -q
```

26 tests cover valid and invalid input, retries, parsing, cost calculation, prompt building, and the evaluation script (sampling, resuming, budget cap, metrics), and that every prompt file renders. None of them calls OpenAI.

## Project structure

```
sdg_api/
  config.py     paths, model, SDG descriptions, OpenAI client (key read from .env)
  prompts.py    prompt template filling and instructions/input split
  judge.py      classify(): OpenAI call, retries, label parsing, cost
  api.py        FastAPI app: /health and /classify
prompts/
  judge/                        prompt templates (v3, relevance, data verification)
  sdg_description.json          SDG names and goal statements (SDGs 1–15)
notebooks/demo.ipynb            starts the API and calls it
scripts/evaluate_judge.py       evaluation against the OSDG human labels
results/                        evaluation outputs (no excerpt texts)
tests/                          test suite (fake OpenAI client)
```

## Next steps

- Score each excerpt with a probability (token log-probabilities) instead of 0/1, report ROC-AUC, and choose the threshold per use case.
- A real panel: judges from different model families (e.g. GPT, Claude, Gemini), whose errors are less correlated than different wordings of one model.
- Confirm any chosen set-up on fresh excerpts not used for the comparison.
- Compare against the share of humans who accepted each label, not only the majority.
- Turn the unanimous excerpts into a fixed test set with a minimum accuracy, checked automatically before any prompt or model change.
- Add a budget cap and API-key authentication before any public deployment, plus a Dockerfile.

## Author

Fernando Díaz, PhD candidate (IÉSEG School of Management), working on NLP and LLMs for sustainability reporting.
