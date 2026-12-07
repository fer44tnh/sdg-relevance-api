"""MLflow tracking and model registry. Runs against a throw-away SQLite store in tmp_path:
no server, no network, no key. Skipped when MLflow is not installed."""

import json

import joblib
import pytest

mlflow = pytest.importorskip('mlflow')

from mlops import registry, tracking  # noqa: E402
from sdg_api import config  # noqa: E402
from sdg_api.predictor import ModelUnavailable, load_predictor_from_registry  # noqa: E402
from tests.test_predict import WATER, model_path  # noqa: E402,F401  (fixture re-used)

REPO_RESULTS = config.REPO_ROOT / 'results'


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # default artifact location is relative to the working directory
    uri = f'sqlite:///{tmp_path / "mlflow.db"}'
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)


def test_part1_runs_read_the_committed_results():
    runs = {r.name: r for r in tracking.part1_runs(REPO_RESULTS)}
    assert {'judge_v3', 'judge_relevance', 'judge_data_verification', 'judge_panel'} <= set(runs)
    v3 = runs['judge_v3']
    assert v3.metrics['accuracy'] == pytest.approx(0.77)
    assert v3.metrics['cohen_kappa'] == pytest.approx(0.531)
    assert v3.params['model'] == 'gpt-4.1-2025-04-14'
    assert all(p.is_file() for p in v3.artifacts)


def test_part2_runs_read_the_committed_results():
    runs = {r.name: r for r in tracking.part2_runs(REPO_RESULTS)}
    a = runs['tfidf_T0']
    assert a.metrics['macro_f1'] == pytest.approx(0.7432, abs=1e-4)
    assert a.metrics['macro_f1_ci_low'] < a.metrics['macro_f1'] < a.metrics['macro_f1_ci_high']
    assert {'macro_f1_unanimous', 'macro_f1_clear', 'macro_f1_narrow', 'ece'} <= set(a.metrics)
    assert a.params['C'] == 3 and a.tags['eval_set'].startswith('full test set')
    llm = runs['llm_llama3_2_3b']
    assert 'ece' not in llm.metrics                 # ranks, not probabilities
    assert llm.tags['eval_set'].startswith('300-excerpt')
    assert runs['tfidf_T0_llm300'].tags['eval_set'].startswith('300-excerpt')


def test_log_runs_is_idempotent(store):
    runs = tracking.part2_runs(REPO_RESULTS)
    logged, skipped = tracking.log_runs(runs, 'test-exp')
    assert len(logged) == len(runs) and not skipped
    logged, skipped = tracking.log_runs(runs, 'test-exp')
    assert not logged and len(skipped) == len(runs)
    df = mlflow.search_runs(experiment_names=['test-exp'])
    assert len(df) == len(runs)
    row = df[df['tags.mlflow.runName'] == 'tfidf_T0'].iloc[0]
    assert row['metrics.macro_f1'] == pytest.approx(0.7432, abs=1e-4)


def test_register_promote_and_serve(store, model_path, tmp_path, monkeypatch):
    metrics = tmp_path / 'metrics.json'
    metrics.write_text(json.dumps({'overall': {'macro_f1': 0.9, 'accuracy': 0.9, 'top3_accuracy': 1.0}}))
    v1 = registry.register(model_path, metrics, alias='production')
    v2 = registry.register(model_path)
    assert (v1, v2) == (1, 2)
    assert registry.resolve('models:/sdg-classifier@production') == ('sdg-classifier', 1)

    p = load_predictor_from_registry('models:/sdg-classifier@production')
    assert p.version == 'sdg-classifier/v1'
    assert p.top3(WATER)[0]['sdg'] == 6

    registry.promote(2)                             # promote; then roll back
    assert load_predictor_from_registry('models:/sdg-classifier@production').version == 'sdg-classifier/v2'
    registry.promote(1)
    assert registry.versions()[1] == (1, ['production'], registry.versions()[1][2])


def test_unknown_alias_gives_model_unavailable(store, model_path):
    registry.register(model_path)
    with pytest.raises(ModelUnavailable, match='could not load'):
        load_predictor_from_registry('models:/sdg-classifier@nope')
    with pytest.raises(ModelUnavailable, match='could not load'):
        load_predictor_from_registry('not-a-uri')


def test_api_serves_the_registry_version(store, model_path, monkeypatch):
    from fastapi.testclient import TestClient

    from sdg_api.api import app
    registry.register(model_path, alias='production')
    monkeypatch.setattr(config, 'CLASSIFIER_MODEL_URI', 'models:/sdg-classifier@production')
    with TestClient(app) as c:
        assert c.get('/health').json()['classifier']['model_version'] == 'sdg-classifier/v1'
        r = c.post('/predict', json={'text': WATER})
        assert r.status_code == 200 and r.json()['model_version'] == 'sdg-classifier/v1'
