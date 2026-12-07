"""Log the existing evaluation results to MLflow, without re-running any model or API call.

Every number already lives in a JSON file under results/. This module turns each file into one MLflow run
(parameters, metrics, the JSON and the predictions as artefacts), so the runs can be compared side by side
in the MLflow UI. Re-running is safe: a file that is already logged is skipped (tag `source_file`).

    part1_runs(results_dir)   Part 1, LLM judge: one run per results/judge_metrics_200*.json
    part2_runs(results_dir)   Part 2, classifier: one run per results/part2/metrics_*.json
    log_runs(runs, experiment)
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PART1_EXPERIMENT = 'part1-llm-judge'
PART2_EXPERIMENT = 'part2-sdg-classifier'

# Part 2 run names are '<family>_<details>', e.g. tfidf_T0, embed_bge_small_T0, llm_llama3_2_3b
PART2_FAMILIES = {
    'tfidf': 'A: TF-IDF + LR',
    'embed': 'B: bge-small + LR',
    'zeroshot': 'C: zero-shot bge-small',
    'setfit': 'D: SetFit',
    'frozenlr': 'D baseline: frozen bge-small + LR, same training excerpts',
    'llm': 'E: local LLM (Ollama)',
}


@dataclass
class Run:
    name: str
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)   # paths of files to attach


def _scalar_params(d, prefix=''):
    """Flatten a dict to {key: value}, keeping only scalars (MLflow params are short strings)."""
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(_scalar_params(v, prefix=f'{key}.'))
        elif isinstance(v, (str, int, float, bool)) and len(str(v)) <= 250:
            out[key] = v
    return out


def _metric_key(text):
    """MLflow metric names allow letters, digits, _ - . / and spaces; keep them short and plain."""
    return re.sub(r'[^0-9a-zA-Z_./-]+', '_', text).strip('_').lower()


def part1_runs(results_dir):
    results_dir = Path(results_dir)
    runs = []
    for path in sorted(results_dir.glob('judge_metrics_200*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        variant = path.stem.removeprefix('judge_metrics_200').lstrip('_') or 'v3'
        metrics = {k: d[k] for k in ('accuracy', 'cohen_kappa', 'recall_accepted', 'recall_rejected',
                                     'total_cost_usd', 'cost_per_excerpt_usd', 'n_scored', 'n_failed')
                   if isinstance(d.get(k), (int, float))}
        for row in d.get('by_agreement', []):
            metrics[_metric_key(f"accuracy_{row['band'].split(' (')[0]}")] = row['accuracy']
        params = {'model': d.get('model'), 'prompt': d.get('prompt'), 'seed': d.get('seed'),
                  'n_sampled': d.get('n_sampled'), 'variant': variant}
        preds = results_dir / path.name.replace('judge_metrics_', 'judge_predictions_').replace('.json', '.csv')
        runs.append(Run(
            name=f'judge_{variant}',
            params={k: v for k, v in params.items() if v is not None},
            metrics=metrics,
            tags={'part': '1', 'task': 'binary relevance vs. human majority',
                  'eval_set': '200 OSDG excerpts, balanced by SDG and human decision',
                  'source_file': path.name},
            artifacts=[p for p in (path, preds) if p.is_file()],
        ))
    return runs


def part2_runs(results_dir):
    part2 = Path(results_dir) / 'part2'
    runs = []
    for path in sorted(part2.glob('metrics_*.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        name = d.get('model') or path.stem.removeprefix('metrics_')
        family = name.split('_')[0]
        subset = name.endswith('_llm300') or family == 'llm'
        overall = d.get('overall', {})
        ci = overall.get('ci', {})

        metrics = {}
        for m in ('macro_f1', 'accuracy', 'top3_accuracy'):
            if isinstance(overall.get(m), (int, float)):
                metrics[m] = overall[m]
            if isinstance(ci.get(m), dict):
                metrics[f'{m}_ci_low'] = ci[m]['ci_low']
                metrics[f'{m}_ci_high'] = ci[m]['ci_high']
        calib = overall.get('calibration') or {}
        if calib.get('meaningful') and isinstance(calib.get('ece'), (int, float)):
            metrics['ece'] = calib['ece']
        for band, b in (d.get('by_agreement_band') or {}).items():
            if isinstance(b.get('macro_f1'), (int, float)):
                metrics[f'macro_f1_{band}'] = b['macro_f1']
        timing = d.get('timing') or {}
        if isinstance(timing.get('seconds_per_1000_texts'), (int, float)):
            metrics['seconds_per_1000_texts'] = timing['seconds_per_1000_texts']
        if isinstance(d.get('model_size_mb'), (int, float)):
            metrics['model_size_mb'] = d['model_size_mb']
        if isinstance(overall.get('n'), int):
            metrics['n_test'] = overall['n']

        notes = d.get('notes') if isinstance(d.get('notes'), dict) else {}
        params = {'family': PART2_FAMILIES.get(family, family),
                  **_scalar_params({k: v for k, v in notes.items() if k != 'n_train_per_sdg'})}
        preds = part2 / path.name.replace('metrics_', 'preds_').replace('.json', '.csv')
        runs.append(Run(
            name=name,
            params=params,
            metrics=metrics,
            tags={'part': '2', 'task': 'multi-class SDG 1-15',
                  'eval_set': ('300-excerpt test subset, balanced by SDG' if subset
                               else 'full test set, document-level split'),
                  'is_probability': str(d.get('is_probability')),
                  'source_file': path.name},
            artifacts=[p for p in (path, preds) if p.is_file()],
        ))
    return runs


def log_runs(runs, experiment, replace=False):
    """Log each Run to `experiment`. Returns (logged, skipped) run names."""
    import mlflow

    exp = mlflow.set_experiment(experiment)
    client = mlflow.MlflowClient()
    logged, skipped = [], []
    for run in runs:
        existing = client.search_runs([exp.experiment_id],
                                      filter_string=f"tags.source_file = '{run.tags['source_file']}'")
        if existing and not replace:
            skipped.append(run.name)
            continue
        for old in existing:
            client.delete_run(old.info.run_id)
        with mlflow.start_run(run_name=run.name):
            mlflow.log_params(run.params)
            mlflow.log_metrics(run.metrics)
            mlflow.set_tags(run.tags)
            for path in run.artifacts:
                mlflow.log_artifact(str(path), artifact_path='results')
        logged.append(run.name)
    return logged, skipped
