"""Tests for POST /predict with a tiny TF-IDF + LR model fitted here and saved in tmp_path.
No files from models/, no data/, no key, no internet."""

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sdg_api import config, judge
from sdg_api.api import app
from sdg_api.predictor import ModelUnavailable, load_predictor, truncate
from tests.test_api import FakeClient

TRAIN = {
    6: ['clean drinking water and sanitation in villages', 'water supply wells and sanitation toilets',
        'safe water access and hygiene for households'],
    13: ['climate change adaptation and carbon emissions', 'greenhouse gas emissions and global warming',
         'climate mitigation policy reduces carbon'],
    4: ['primary school education and teachers', 'students learning in schools and literacy',
        'education quality and school enrolment'],
    7: ['renewable energy solar and wind power', 'electricity access and clean energy',
        'energy efficiency and solar power grids'],
}
WATER = 'Access to clean drinking water and sanitation in rural villages has doubled.'


@pytest.fixture
def model_path(tmp_path):
    texts = [t for ts in TRAIN.values() for t in ts]
    y = [k for k, ts in TRAIN.items() for _ in ts]
    model = Pipeline([('tfidf', TfidfVectorizer()), ('lr', LogisticRegression(C=10, max_iter=1000))]).fit(texts, y)
    path = tmp_path / 'tiny_tfidf.joblib'
    joblib.dump(model, path)
    return path


@pytest.fixture
def client(monkeypatch):
    """TestClient with the startup (lifespan) run against the given model path."""
    clients = []

    def make(path):
        monkeypatch.setattr(config, 'CLASSIFIER_MODEL_PATH', path)
        c = TestClient(app)
        c.__enter__()            # runs the startup, i.e. loads the model once
        clients.append(c)
        return c
    yield make
    for c in clients:
        c.__exit__(None, None, None)


# --- /predict ---------------------------------------------------------------

def test_predict_returns_top3(client, model_path):
    r = client(model_path).post('/predict', json={'text': WATER})
    body = r.json()
    assert r.status_code == 200
    assert [s['sdg'] for s in body['top3']][0] == 6
    assert len(body['top3']) == 3 and body['top3'][0]['name'] == config.SDG_DESCRIPTIONS['6']['name']
    probs = [s['probability'] for s in body['top3']]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs) and sum(probs) <= 1 + 1e-9
    assert body['model'] == 'tiny_tfidf' and body['model_version'].startswith('sha256:')
    assert body['latency_ms'] >= 0 and body['warning'] is None


def test_model_is_loaded_once_at_startup(client, model_path, monkeypatch):
    c = client(model_path)
    monkeypatch.setattr(joblib, 'load', lambda *a, **k: pytest.fail('model loaded again per request'))
    for _ in range(3):
        assert c.post('/predict', json={'text': WATER}).status_code == 200


def test_long_text_is_truncated_with_warning(client, model_path, monkeypatch):
    monkeypatch.setattr(config, 'MAX_PREDICT_CHARS', len(WATER))
    text = WATER + ' greenhouse gas emissions and global warming' * 50   # the climate part is cut off
    body = client(model_path).post('/predict', json={'text': text}).json()
    assert body['top3'][0]['sdg'] == 6
    assert body['warning'] == (f'text was truncated: it had {len(text):,} characters and only the first '
                               f'{len(WATER):,} were used')


@pytest.mark.parametrize('payload', [{'text': ''}, {'text': '   \n'}, {}, {'text': None}])
def test_invalid_input_is_422(client, model_path, payload):
    assert client(model_path).post('/predict', json=payload).status_code == 422


def test_missing_model_gives_503_and_classify_still_works(client, tmp_path, monkeypatch):
    c = client(tmp_path / 'nope.joblib')
    r = c.post('/predict', json={'text': WATER})
    assert r.status_code == 503
    assert 'nope.joblib' in r.json()['detail']['reason'] and '/classify is not affected' in r.json()['detail']['error']
    monkeypatch.setattr(judge, 'get_client', lambda: FakeClient('{"label": 1}'))
    assert c.post('/classify', json={'text': WATER, 'sdg': 6}).json()['label'] == 1
    health = c.get('/health').json()
    assert health['status'] == 'ok' and health['classifier']['loaded'] is False


def test_health_reports_the_loaded_model(client, model_path):
    cl = client(model_path).get('/health').json()['classifier']
    assert cl['loaded'] is True and cl['model'] == 'tiny_tfidf' and cl['error'] is None


def test_without_startup_predict_is_503():
    """A plain TestClient (no `with`) never runs the startup, like the Part 1 tests: /predict is 503, nothing crashes."""
    app.state.predictor = None
    assert TestClient(app).post('/predict', json={'text': WATER}).status_code == 503


# --- loading and truncation -------------------------------------------------

def test_corrupt_or_wrong_files_are_refused(tmp_path):
    bad = tmp_path / 'corrupt.joblib'
    bad.write_bytes(b'not a joblib file')
    with pytest.raises(ModelUnavailable, match='could not load'):
        load_predictor(bad)
    wrong = tmp_path / 'dict.joblib'
    joblib.dump({'a': 1}, wrong)
    with pytest.raises(ModelUnavailable, match='not a classifier'):
        load_predictor(wrong)


def test_model_that_needs_vectors_not_text_is_refused(tmp_path):
    lr = LogisticRegression().fit([[0.0], [1.0], [2.0]], [1, 2, 3])
    path = tmp_path / 'vectors.joblib'
    joblib.dump(lr, path)
    with pytest.raises(ModelUnavailable, match='does not accept raw text'):
        load_predictor(path)


def test_version_changes_with_the_file(model_path, tmp_path):
    v1 = load_predictor(model_path).version
    other = tmp_path / 'other.joblib'
    model = Pipeline([('tfidf', TfidfVectorizer()), ('lr', LogisticRegression())]).fit(
        ['water', 'climate', 'school'], [6, 13, 4])
    joblib.dump(model, other)
    assert load_predictor(model_path).version == v1 != load_predictor(other).version


@pytest.mark.parametrize('n, cut', [(10, False), (11, True)])
def test_truncate_boundary(n, cut):
    text, warning = truncate('x' * n, 10)
    assert len(text) == 10 if cut else len(text) == n
    assert (warning is not None) == cut


# --- demo page --------------------------------------------------------------

def test_demo_page_is_served():
    r = TestClient(app).get('/')
    assert r.status_code == 200 and r.headers['content-type'].startswith('text/html')
    assert '<textarea' in r.text and "fetch('/predict'" in r.text
