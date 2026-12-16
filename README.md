# SDG relevance API: LLMs and NLP models vs. human annotators

[![tests](https://github.com/fer44tnh/sdg-relevance-api/actions/workflows/tests.yml/badge.svg)](https://github.com/fer44tnh/sdg-relevance-api/actions/workflows/tests.yml)

**How well do LLMs and classical NLP models agree with human annotators when labelling sustainability texts against the UN Sustainable Development Goals (SDGs)?** This repository evaluates both on the [OSDG Community Dataset](https://doi.org/10.5281/zenodo.5550238) (32,120 excerpts labelled by volunteers) and serves the models through one FastAPI service.

It comes from my PhD research on human vs. LLM annotation of sustainability texts.

- **Part 1: LLM as a judge** (`POST /classify`). GPT-4.1 answers the same yes/no question as the human volunteers: is this excerpt relevant to this SDG? Its answers are compared with the human majority, with token usage and cost reported for every call.
- **Part 2: multi-class classifier** (`POST /predict`). Five free models, from TF-IDF to a local LLM, predict which of SDGs 1–15 an excerpt is about. All run on CPU and are compared on the same held-out documents.

## Results at a glance

| Question | Result |
|---|---|
| Does GPT-4.1 agree with the human majority? | **77%** accuracy (95% CI 71–82%), Cohen's kappa **0.53**, on 200 balanced excerpts |
| ...where the humans were unanimous? | **97%** (n = 75). Where the humans were split: 55% (n = 78) |
| Does the prompt wording matter? | It shifts the acceptance threshold, not the ranking: three prompts are perfectly nested on all 200 excerpts, and no difference is significant (exact McNemar) |
| What does the LLM judge cost? | **$0.00066** per excerpt, about $21 for the whole dataset |
| Best classifier for SDGs 1–15 | **TF-IDF + logistic regression**: macro-F1 **0.743** [0.697, 0.770] on 3,866 test excerpts, tied with bge-small embeddings + LR but about 200× faster |
| Do the models do better where humans agree? | Yes, for every model: macro-F1 falls by 0.21–0.24 from unanimous to narrow human votes |

Every interval is a 95% confidence interval; Part 2 intervals come from a bootstrap over documents, matching a document-level train/test split.

**Built with:** Python, FastAPI, Pydantic, OpenAI API, scikit-learn, sentence-transformers, SetFit, Ollama (Llama 3.2 3B), pandas, matplotlib, MLflow (tracking and model registry), Docker, pytest, GitHub Actions.

**Contents:** [Part 1: LLM judge](#example) · [Evaluation against human annotators](#evaluation-against-human-annotators) · [Part 2: multi-class classifier](#part-2-multi-class-classifier) · [Docker and MLflow](#packaging-experiment-tracking-and-model-versioning) · [Run it locally](#run-it-locally) · [Tests](#tests) · [Project structure](#project-structure)

> **This repository is an example, not a hosted service.** Nothing runs online. To try it, you run it on your own machine; `/classify` needs your own OpenAI key, `/predict` needs no key.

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
caller (notebook, script, demo page at /)
   │  POST /classify {"text", "sdg"}            POST /predict {"text"}
   ▼                                            ▼
sdg_api/api.py        FastAPI: validates input, maps errors to HTTP status codes
   │                                            │
   ▼                                            ▼
sdg_api/judge.py      prompt, OpenAI call,      sdg_api/predictor.py   loads the trained
                      {"label": 0|1}, cost                             classifier, top-3 SDGs
   │
   ▼
sdg_api/prompts.py    fills the prompt template and splits it into system instructions / user input
```

| Endpoint | What it does | OpenAI call? |
|---|---|---|
| `GET /` | Demo page: paste a text, see the top-3 SDGs from `/predict` | No |
| `GET /health` | Checks the server is up; returns the judge model and prompt version, valid SDGs, and whether the classifier is loaded | No |
| `POST /classify` | Part 1: judges one excerpt against one SDG | Yes, 1 (more only on retry) |
| `POST /predict` | Part 2: returns the 3 most probable SDGs with probabilities, the model version and the latency | No |

**Errors**

| Status | When |
|---|---|
| 422 | SDG outside 1–15, or empty / blank text. Rejected before any OpenAI call. |
| 502 | The model gave no valid `{"label": 0\|1}` after 3 attempts (the response includes the raw answer and the cost already spent), or OpenAI returned an error. |
| 503 | `/predict` only: the classifier model file is missing or invalid (see "Run it locally"). `/classify` keeps working. |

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

Requires Python 3.10+. `/classify` also needs your own OpenAI API key.

```bash
git clone https://github.com/fer44tnh/sdg-relevance-api.git
cd sdg-relevance-api
pip install -r requirements.txt

cp .env.example .env        # then put your own key in .env (never committed)
uvicorn sdg_api.api:app --reload
```

Open http://127.0.0.1:8000/ for the demo page, http://127.0.0.1:8000/docs to try the endpoints in the browser, or see [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

**`/predict` needs a trained model.** Trained models are not committed (`models/` is git-ignored). Train model A once (TF-IDF + logistic regression, CPU only) with the OSDG CSV in `data/`:

```bash
pip install -r requirements-ml.txt   # see the comments in the file for the CPU build of PyTorch
python scripts/prepare_data.py --data data/osdg-community-dataset-v21-09-30.csv
python scripts/run_classifier.py --model tfidf     # writes models/tfidf_lr.joblib
```

Until then, `/predict` answers 503 and everything else works.

From Python:

```python
import requests
r = requests.post("http://127.0.0.1:8000/classify",
                  json={"text": "Access to clean drinking water in rural villages", "sdg": 6})
print(r.json()["decision"], r.json()["cost_usd"])

r = requests.post("http://127.0.0.1:8000/predict",
                  json={"text": "Access to clean drinking water in rural villages"})
print(r.json()["top3"])
```

## Tests

```bash
pytest -q
```

161 tests, run on every push by GitHub Actions. They cover the API (valid and invalid input, retries, parsing, cost, the 503 path of `/predict`), prompt building, the judge evaluation script (sampling, resuming, budget cap, metrics), the classifier code (labels and document-level split, metrics and bootstrap, each model, plots, report), and MLflow tracking and model versioning. None of them calls OpenAI or needs the dataset. Heavy models are replaced by small fakes in the tests, so CI installs only `requirements.txt`.

## Project structure

```
sdg_api/                        the API
  config.py                     paths, models, SDG descriptions, OpenAI client (key read from .env)
  prompts.py                    prompt template filling and instructions/input split
  judge.py                      Part 1: classify(): OpenAI call, retries, label parsing, cost
  predictor.py                  Part 2: loads the trained classifier, top-3 SDGs
  api.py                        FastAPI app: /, /health, /classify, /predict
  static/index.html             demo page for /predict
mlops/                          MLflow: tracking.py (results -> runs), registry.py (versions, aliases, loading)
sdg_classifier/                 Part 2: data, models and evaluation
  data.py                       labels from votes, agreement bands, document-level split
  evaluate.py                   macro-F1, top-3, ECE, document-level bootstrap, paired comparisons
  models/                       tfidf, embeddings, zeroshot, setfit_model, local_llm
  plots.py, report.py           figures and result files
prompts/
  judge/                        Part 1 prompt templates (v3, relevance, data verification)
  multiclass/                   Part 2 prompt for the local LLM
  sdg_description.json          SDG names and goal statements (SDGs 1–15)
scripts/
  evaluate_judge.py             Part 1: evaluation against the OSDG human labels
  prepare_data.py               Part 2: labels and train/validation/test split
  run_classifier.py             Part 2: trains and scores one model
  make_readme_figures.py        figures used in this README
  log_results_to_mlflow.py      logs every result file as an MLflow run
  model_registry.py             register / promote / list model versions
Dockerfile, docker-compose.yml  API image; API + MLflow server
splits/                         excerpt IDs of the train / validation / test split
notebooks/
  demo.ipynb                    starts the API and calls it
  part2_classifier.ipynb        full Part 2 analysis
results/                        evaluation outputs (no excerpt texts); Part 2 in results/part2/
tests/                          test suite (fake OpenAI client, no dataset needed)
```

## Part 2: multi-class classifier

Part 1 asks an LLM whether one excerpt is relevant to one given SDG. Part 2 asks a different question: **which of SDGs 1–15 is this excerpt about?** Five free models run on a 2-core CPU with no GPU, all scored on the same held-out documents. Every number below comes from a file in [`results/part2/`](results/part2/), and the full analysis, with per-SDG results, confusion matrices and calibration plots, is in [`notebooks/part2_classifier.ipynb`](notebooks/part2_classifier.ipynb).

### Labels: from accept/reject votes to one SDG per excerpt

OSDG-CD does not give each excerpt a free-choice SDG label. Each excerpt comes with **one candidate SDG**, and volunteers voted to accept or reject that candidate. We turn the votes into a class label as follows:

| Votes on the candidate SDG | Excerpts | What we do |
|---|---:|---|
| More accept than reject | 25,788 (80.3%) | **Kept**, with the candidate SDG as its class |
| More reject than accept | 5,260 | Dropped |
| Tie | 1,072 | Dropped |
| **Total (SDGs 1–15)** | **32,120** (from 2,683 documents) | |

- **Why rejected excerpts are dropped.** A rejection says the excerpt is *not* about the candidate SDG. It does not say which SDG it *is* about, if any, so it gives no class label.
- **Why ties are dropped.** With equal votes on each side, there is no majority to say whether the candidate SDG applies.
- **Agreement bands.** Kept excerpts are also grouped by how strongly the volunteers agreed, with agreement = |accept − reject| / (accept + reject):
  - *unanimous*: agreement = 1;
  - *clear*: agreement of at least 0.5 and below 1;
  - *narrow*: agreement below 0.5.

  The test set is 53% unanimous, 24% clear and 23% narrow.
- **No duplicates.** There were no exact duplicate excerpts (compared after lowercasing and collapsing whitespace).
- **Class imbalance.** The 15 classes are unbalanced: in the test set, SDG 12 has 58 excerpts and SDG 5 has 487.
- **Main metric.** Macro-F1 weights every SDG equally, so it is the main metric.

### Split by document, not by excerpt

OSDG-CD excerpts are cut from longer documents (reports and papers), and excerpts from the same report share vocabulary, names, acronyms and topic. With a random split, the model would be tested on excerpts whose sibling excerpts it trained on, so it could score well by recognising the *report* rather than the *SDG*. We therefore split by **document**, so all excerpts of a report stay in one split. The split is stratified by SDG, with a fixed seed of 42 (`StratifiedGroupKFold`):

| Split | Excerpts | Documents |
|---|---:|---:|
| Train | 18,033 (70%) | 1,835 |
| Validation | 3,889 (15%) | 390 |
| Test | 3,866 (15%) | 390 |

We did not measure how much a random split would inflate scores on OSDG-CD. The document-level split is a design choice, not a tested effect.

### Models

All five models are free, run locally on CPU and need no API key:

| | Model | What it is |
|---|---|---|
| A | **TF-IDF + logistic regression** | Word and bigram features; `C` tuned on validation |
| B | **bge-small + logistic regression** | [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) sentence embeddings (frozen) with a logistic-regression head |
| C | **Zero-shot bge-small** | Cosine similarity between each excerpt and the 15 UN goal statements. No OSDG labels are used; only a temperature is fitted on validation |
| D | **SetFit, N = 16** | bge-small fine-tuned on 16 labelled excerpts per SDG (240 in total) |
| E | **Llama 3.2 3B** | Run locally with [Ollama](https://ollama.com), asked for its top-3 SDGs. Scored on a 300-excerpt subset only (see below) |

### Main results

Every interval is a **95% confidence interval** from a bootstrap that resamples *documents* (1,000 resamples), matching the document-level split. Model differences are judged with a **paired** bootstrap on the same resamples.

**Full test set (3,866 excerpts, 390 documents): models A–D**

| Model | Macro-F1 [95% CI] | Accuracy [95% CI] | Top-3 accuracy [95% CI] | ECE | Seconds per 1,000 texts | Size on disk | Cost |
|---|---|---|---|---:|---:|---:|---:|
| A: TF-IDF + LR | 0.743 [0.697, 0.770] | 0.784 [0.747, 0.819] | 0.936 [0.919, 0.952] | 0.187 | 0.22 | 23 MB | $0 |
| B: bge-small + LR | 0.735 [0.690, 0.763] | 0.779 [0.742, 0.815] | 0.944 [0.930, 0.956] | 0.065 | 43 | 128 MB | $0 |
| C: zero-shot bge-small | 0.427 [0.385, 0.468] | 0.425 [0.383, 0.477] | 0.781 [0.740, 0.818] | 0.064 (approx.) | 45 | 128 MB | $0 |
| D: SetFit N = 16 | 0.683 [0.640, 0.711] | 0.748 [0.707, 0.789] | 0.914 [0.893, 0.932] | 0.271 | 44 | 128 MB | $0 |

**300-excerpt subset (20 per SDG, from the test set): models A–E**

| Model | Macro-F1 [95% CI] | Accuracy [95% CI] | Top-3 accuracy [95% CI] | ECE | Seconds per 1,000 texts | Size on disk | Cost |
|---|---|---|---|---:|---:|---:|---:|
| A: TF-IDF + LR | 0.787 [0.718, 0.836] | 0.787 [0.728, 0.844] | 0.910 [0.873, 0.946] | 0.184 | 0.22 | 23 MB | $0 |
| B: bge-small + LR | 0.768 [0.696, 0.812] | 0.770 [0.702, 0.828] | 0.923 [0.888, 0.958] | 0.058 | 43 | 128 MB | $0 |
| C: zero-shot bge-small | 0.483 [0.407, 0.540] | 0.490 [0.412, 0.568] | 0.807 [0.753, 0.856] | 0.095 (approx.) | 45 | 128 MB | $0 |
| D: SetFit N = 16 | 0.701 [0.631, 0.742] | 0.717 [0.639, 0.780] | 0.913 [0.878, 0.948] | 0.238 | 44 | 128 MB | $0 |
| E: Llama 3.2 3B (Ollama) | 0.550 [0.473, 0.601] | 0.537 [0.477, 0.603] | 0.810 [0.762, 0.857] | n/a | 4,493 | 1,926 MB | $0 |

How to read the tables:

- **Cost** is $0 for every model: open models running locally, with no paid API. Electricity is not counted.
- **ECE** (expected calibration error, 10 bins) shows how far predicted probabilities are from observed accuracy. It has no confidence interval.
  - C's scores are a softmax over similarities, so its ECE is only approximate.
  - E returns ranks, not probabilities, so ECE does not apply.
- **Speed and size** are the same in both tables because they are properties of the model; only the scores are recomputed on the subset.
- **Subset scores are not comparable with full-test scores.** The subset is balanced by SDG, while the full test set is not.

What the paired comparisons support:

- **A and B are tied.** B − A = −0.008 [−0.026, +0.009] in macro-F1. A is about 200× faster per text and 5.6× smaller on disk. B's probabilities are better calibrated (ECE 0.065 vs 0.187); A's are *under*-confident, meaning it is right more often than its probabilities say.
- **SetFit with 16 labelled excerpts per SDG (D) is below A and B.**
  - D − A = −0.061 [−0.086, −0.031].
  - D − B = −0.052 [−0.072, −0.031].
  - Fine-tuning does help at that size: compared with a frozen bge-small + LR trained on the same 240 excerpts, D − frozen = +0.026 [+0.006, +0.046].
- **Zero-shot (C) is far below the trained models.** C − A = −0.316 [−0.353, −0.263]. The goal statements alone are not enough.
- **Llama 3.2 3B (E) is below A, B and D on the subset.**
  - E − A = −0.237 [−0.316, −0.165].
  - E − B = −0.218 [−0.295, −0.143].
  - E − D = −0.152 [−0.228, −0.078].
  - It is not reliably better than zero-shot bge-small: E − C = +0.067 [−0.008, +0.134].
  - It is also about 20,000× slower than A.

### Speed vs accuracy

![Macro-F1 with 95% CI against CPU seconds per 1,000 texts, log scale](results/part2/f1_vs_time.png)

Timings come from one run per model on the machine below:

- **A and D:** the full test set.
- **B and C:** 1,000 random test texts, with no embedding cache.
- **E:** the 300-excerpt subset, one Ollama call per excerpt.

Read them as orders of magnitude, not exact ratios. The chart is drawn by `python scripts/make_readme_figures.py`.

### Results by agreement band (full test set)

Macro-F1 [95% CI] by how strongly the volunteers agreed on the label:

| Model | Unanimous (n = 2,059) | Clear (n = 924) | Narrow (n = 883) |
|---|---|---|---|
| A: TF-IDF + LR | 0.817 [0.774, 0.845] | 0.726 [0.667, 0.763] | 0.581 [0.519, 0.620] |
| B: bge-small + LR | 0.807 [0.764, 0.832] | 0.725 [0.666, 0.763] | 0.579 [0.522, 0.617] |
| C: zero-shot bge-small | 0.499 [0.456, 0.536] | 0.390 [0.336, 0.433] | 0.288 [0.245, 0.333] |
| D: SetFit N = 16 | 0.749 [0.704, 0.781] | 0.665 [0.608, 0.705] | 0.538 [0.481, 0.578] |

For every model, the score falls by 0.21–0.24 from unanimous to narrow excerpts, and the unanimous and narrow intervals do not overlap. Narrow excerpts are the ones the volunteers themselves nearly split on. These numbers cannot tell model errors on hard texts apart from noisier labels. The same breakdown for the 300-excerpt subset, including model E, is in the notebook. Its intervals are much wider: the narrow band there has 61 excerpts.

### Training-threshold experiment (model A)

Should low-agreement excerpts be removed from *training*? Model A was retrained four times, each time keeping only training excerpts whose agreement is at least a threshold. Validation and test were unchanged, and `C` was retuned each time.

| Version | Agreement ≥ | Training excerpts | Validation macro-F1 | Test macro-F1 [95% CI] | Test ECE |
|---|---:|---:|---:|---|---:|
| T0 (selected) | 0 | 18,033 | 0.752 | 0.743 [0.697, 0.770] | 0.187 |
| T1 | 0.33 | 17,136 | 0.748 | 0.741 [0.695, 0.767] | 0.189 |
| T2 | 0.5 | 14,046 | 0.747 | 0.746 [0.700, 0.773] | 0.113 |
| T3 | 0.75 | 10,383 | 0.737 | 0.745 [0.700, 0.769] | 0.134 |

- **Overall:** dropping up to 42% of the training data (T3) did not change test macro-F1. None of the 6 paired differences between versions has a 95% CI that excludes 0, and all are below 0.006 in size.
- **By band:** none of the 18 band-level differences has a 95% CI that excludes 0.
- **Top-3 accuracy:** T3 is lower than T0–T2 by 0.010–0.013, and those CIs exclude 0.
- **ECE:** T2 and T3 have a lower ECE, but ECE has no CI here.
- **Choice:** T0 had the best validation macro-F1, so it is the version the API serves (`POST /predict`).

### Machine and compute

Everything in Part 2 runs on **CPU with free, open models**: no GPU and no paid API. The machine was a virtual machine with:

- an Intel Xeon Platinum 8370C (2 cores / 4 threads, 2.8 GHz);
- 16 GB RAM;
- no GPU;
- Windows 10.

Full details and library versions are in [`results/part2/machine.json`](results/part2/machine.json). The heavy dependencies are kept in `requirements-ml.txt` (CPU build of PyTorch), so CI installs only `requirements.txt`.

To reproduce (needs the OSDG CSV in `data/` and `requirements-ml.txt`; model E also needs Ollama):

```bash
python scripts/prepare_data.py --data data/osdg-community-dataset-v21-09-30.csv
python scripts/run_classifier.py --model tfidf        # A, including T0-T3
python scripts/run_classifier.py --model embed        # B (embeds all excerpts once: 20 min here)
python scripts/run_classifier.py --model zeroshot     # C
python scripts/run_classifier.py --model setfit       # D (training: 23 min here)
python scripts/run_classifier.py --model llm          # E (300 excerpts: 22 min here)
python scripts/make_readme_figures.py
```

### Comparability with published OSDG-CD results

Published results on OSDG-CD use other label filters, other dataset releases and other class sets. None of the three below reports a document-level split: Angin et al. use random cross-validation, LëtzSDG samples its OSDG-CD texts at random, and Cadeddu et al. do not say how they split. Our numbers are therefore **not directly comparable** with theirs. They are reference points only, each on a different setup:

| Study | Setup | Reported result |
|---|---|---|
| Angin et al. (2022), *Sustainability* | OSDG-CD 04.2022 release; agreement ≥ 0.6 and more accepts than rejects; 15 SDGs; random 5-fold cross-validation; TF-IDF + LR / SVM, BERT-large, RoBERTa-large | F1 0.88 (LR), 0.89 (SVM), 0.92 (RoBERTa-large); the F1 averaging is not stated |
| Cadeddu et al. (2025), *IEEE Access* | OSDG-CD October-2023 release; SDGs 1–16 plus "Other"; accepts > 2 × rejects and agreement ≥ 0.75; balanced classes | Macro-F1 0.77 (GPT-3.5), 0.75 (flan-t5-large) |
| Bergeron et al. (2025), LëtzSDG, IEEE BigData | Evaluation set of 1,869 texts: 1,000 random OSDG-CD excerpts with agreement ≥ 0.75 plus 869 SDGi Corpus texts; 17 SDGs; models trained on other data or zero-shot | Macro-F1 0.85 (LëtzSDG, 110M BERT-type), 0.68 (Llama 3.2 3B zero-shot), 0.56 (BART-large-MNLI zero-shot), 0.88–0.91 (closed LLMs) |

Our test set keeps *every* majority-accepted excerpt, including the 23% in the narrow band. The studies above restrict to agreement ≥ 0.6 or ≥ 0.75, and on our own data scores are clearly higher on the higher-agreement bands (see above).

### Limitations

- **Single-label data.** Each excerpt has one candidate SDG, but many excerpts plausibly touch several. A "wrong" top-1 prediction can be a reasonable second SDG; top-3 accuracy is reported partly for this reason.
- **Unknown provenance.** The release does not fully document how excerpts were selected and how each excerpt's candidate SDG was chosen, so any selection bias in that step carries over into the labels.
- **Possible pretraining contamination.** OSDG-CD has been public since at least 2021. Llama 3.2 3B, and to a lesser degree the bge-small encoder, may have seen some of it during pretraining. This cannot be checked from outside.
- **CPU timing depends on the machine.** Timings are single runs on a shared virtual machine, with different batch sizes per model. Expect other hardware to give different absolute numbers; only the orders of magnitude are likely to hold.
- **Small samples.** Model E was scored on 300 excerpts only, so its intervals are wide. SetFit was run at a single size (16 per SDG) and seed.

### Data credit

OSDG Community Dataset (OSDG-CD), by OSDG, UNDP IICPSD SDG AI Lab and PPMI, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), DOI [10.5281/zenodo.5550238](https://doi.org/10.5281/zenodo.5550238). This project uses the 2021-09-30 release. The data is not redistributed here: `results/part2/` holds only excerpt IDs, labels, predictions and metrics.

References:

- Angin, M., Taşdemir, B., Yılmaz, C. A., Demiralp, G., Atay, M., Angin, P., & Dikmener, G. (2022). A RoBERTa approach for automated processing of sustainability reports. *Sustainability*, 14(23), 16139. https://doi.org/10.3390/su142316139
- Cadeddu, A., et al. (2025). A comparative study of task adaptation techniques of large language models for identifying Sustainable Development Goals. *IEEE Access*, 13, 175271–175291. https://doi.org/10.1109/ACCESS.2025.3618017
- Bergeron, L., François, J., State, R., & Hilger, J. (2025). Leveraging large language models to build computationally efficient models for sustainable finance investment decision support (LëtzSDG). *IEEE BigData 2025*. https://doi.org/10.1109/BigData66926.2025.11402269

## Packaging, experiment tracking and model versioning

The API ships as a Docker image, every evaluation run is tracked in **MLflow**, and `/predict` serves a model version from the **MLflow Model Registry**, so a new model can be promoted or rolled back without touching the code.

```
                 docker compose up
 ┌────────────────────────────┐        ┌───────────────────────────────────┐
 │ api (FastAPI, port 8000)   │ ─────▶ │ mlflow (tracking server, 5000)    │
 │ /classify  /predict        │  loads │  experiments: part1-llm-judge,    │
 │ serves                     │        │               part2-sdg-classifier│
 │ sdg-classifier@production  │        │  registry:    sdg-classifier v1,  │
 └────────────────────────────┘        │               v2, ... + aliases   │
                                       └───────────────────────────────────┘
```

**Run it**

```bash
docker compose up -d                        # API: http://127.0.0.1:8000   MLflow UI: http://127.0.0.1:5000
pip install -r requirements-mlops.txt
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

python scripts/log_results_to_mlflow.py     # every result in results/ becomes an MLflow run
python scripts/model_registry.py register models/tfidf_lr.joblib \
    --metrics results/part2/metrics_tfidf_T0.json --promote
docker compose restart api                  # /predict now serves sdg-classifier@production
```

The API image alone also works: `docker build -t sdg-relevance-api .` then `docker run -p 8000:8000 --env-file .env -v "$PWD/models:/app/models:ro" sdg-relevance-api`.

**Experiment tracking.** `scripts/log_results_to_mlflow.py` turns each result file into one MLflow run, without re-running any model or API call: 4 runs for the Part 1 prompt variants (model snapshot, prompt file, accuracy, kappa, recall on accepted and rejected excerpts, cost) and 13 for Part 2 (models A–E, the T0–T3 training-threshold versions and the 300-excerpt subset scores: macro-F1 with its 95% CI bounds, accuracy, top-3, ECE, macro-F1 by agreement band, speed, size, hyperparameters). The metrics JSON and the predictions are attached to each run. Re-running the script skips files already logged. The UI then compares runs side by side, which the JSON files alone do not.


![MLflow UI comparing the Part 2 runs](docs/Model_evaluation.png)

**Model versioning.** `scripts/model_registry.py` registers a trained model as a new version of `sdg-classifier`, with its test metrics, and moves the `production` alias:

| Task | Command |
|---|---|
| Register a new version and serve it | `python scripts/model_registry.py register models/tfidf_lr.joblib --metrics <metrics.json> --promote`, then restart the API |
| See versions and aliases | `python scripts/model_registry.py list` |
| Roll back to version 1 | `python scripts/model_registry.py promote 1`, then restart the API |

When `SDG_CLASSIFIER_MODEL_URI=models:/sdg-classifier@production` is set (as in `docker-compose.yml`), the API resolves the alias at startup and reports the version it loaded in `/health` and in every `/predict` answer (`"model_version": "sdg-classifier/v3"`), so each prediction can be traced to one registered model. Without the variable, the API reads `models/tfidf_lr.joblib` as before. Models are stored in MLflow 3's scikit-learn format (skops), not as pickles.

**Tested:** the tracking and registry tests (`tests/test_mlops.py`) run in CI against a throw-away SQLite store: idempotent logging of the committed results, register, promote, roll back, and the API serving the registry version.

## Next steps

Part 1 (LLM judge):

- Score each excerpt with a probability (token log-probabilities) instead of 0/1, report ROC-AUC, and choose the threshold per use case.
- A real panel: judges from different model families (e.g. GPT, Claude, Gemini), whose errors are less correlated than different wordings of one model.
- An agentic judge: two LLM agents debate whether an excerpt fits the SDG and a third agent decides, compared with single judges and with how much the humans disagreed.
- Confirm any chosen set-up on fresh excerpts not used for the comparison.
- Compare against the share of humans who accepted each label, not only the majority.
- Turn the unanimous excerpts into a fixed test set with a minimum accuracy, checked automatically before any prompt or model change.
- Add a budget cap and API-key authentication before any public deployment.

Part 2 (classifier):

- Fine-tune a full transformer (for example DeBERTa or ClimateBERT) on a GPU and compare it with model A.
- Run SetFit at more sizes and seeds.
- Deploy the classifier endpoint to a cloud service, with request logging and a drift report.
- A retraining pipeline that promotes a new model version only if validation macro-F1 does not drop.

## Author

Fernando Díaz, PhD candidate (IÉSEG School of Management), working on NLP and LLMs for sustainability reporting.
