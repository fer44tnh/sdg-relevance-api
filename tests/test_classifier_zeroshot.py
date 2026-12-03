"""Tests for model C (zero-shot similarity to SDG descriptions) with the fake encoder: no download."""

import json

import numpy as np
import pytest

from sdg_classifier.models import zeroshot as zs
from tests.test_classifier_embeddings import FakeEncoder

# toy descriptions: SDG k is described by two words unique to it
TOY = {k: f'topic{k} word{k}' for k in range(1, 16)}


def test_load_descriptions_from_repo_file():
    d = zs.load_descriptions()
    assert sorted(d) == list(range(1, 16))
    assert d[1] == 'No Poverty: End poverty in all its forms everywhere.'
    assert d[13].startswith('Climate Action: ')


def test_load_descriptions_rejects_missing_sdg(tmp_path):
    p = tmp_path / 'desc.json'
    p.write_text(json.dumps({str(k): {'name': 'n', 'description': 'd'} for k in range(1, 15)}))  # no SDG 15
    with pytest.raises(ValueError):
        zs.load_descriptions(p)


def test_similarity_is_cosine():
    D = zs.embed_descriptions(FakeEncoder(), TOY)
    S = zs.similarity(D, D)
    assert S.shape == (15, 15) and np.allclose(np.diag(S), 1, atol=1e-6) and (S <= 1 + 1e-6).all()


def test_softmax_and_temperature():
    S = np.array([[0.9, 0.5, 0.1] + [0.0] * 12, [0.2, 0.8, 0.3] + [0.0] * 12])
    for tau in (0.01, 0.1, 1.0):
        P = zs.softmax(S, tau)
        assert np.allclose(P.sum(axis=1), 1) and (P >= 0).all()
        assert list(P.argmax(axis=1)) == [0, 1]  # tau never changes the ranking
    assert zs.softmax(S, 0.001)[0, 0] > 0.999          # small tau -> nearly one-hot
    assert np.allclose(zs.softmax(S, 1e6), 1 / 15)      # huge tau -> uniform


def test_log_loss_known_values():
    y = np.array([1, 2])
    assert zs.log_loss(y, np.full((2, 15), 1 / 15)) == pytest.approx(np.log(15))
    P = np.zeros((2, 15))
    P[0, 0], P[1, 1] = 1.0, 0.5
    P[1, 2] = 0.5
    assert zs.log_loss(y, P) == pytest.approx(np.log(2) / 2)


def test_tune_tau_recovers_the_generating_temperature():
    rng = np.random.default_rng(0)
    S = rng.uniform(0.2, 0.8, (4000, 15))
    true_tau = 0.05
    P = zs.softmax(S, true_tau)
    y = np.array([rng.choice(15, p=p) for p in P]) + 1   # labels drawn from softmax(S / 0.05)
    tau, curve = zs.tune_tau(S, y)
    assert tau == pytest.approx(true_tau, rel=0.2) and len(curve) == len(zs.TAU_GRID)
    with pytest.raises(ValueError):                     # optimum outside a too-narrow grid
        zs.tune_tau(S, y, taus=np.array([0.5, 0.7, 1.0]))


def test_predict_top3_three_distinct_sorted_sdgs(tmp_path):
    enc = FakeEncoder()
    D = zs.embed_descriptions(enc, TOY)
    top = zs.predict_top3('topic7 word7', encoder=enc, D=D, tau=0.05)
    sdgs, probs = [s for s, _ in top], [p for _, p in top]
    assert len(top) == 3 and len(set(sdgs)) == 3 and sdgs[0] == 7
    assert all(isinstance(s, int) and 1 <= s <= 15 for s in sdgs)
    assert all(0 <= p <= 1 for p in probs) and probs == sorted(probs, reverse=True)

    path = zs.save_model(D, 0.05, 'fake', zs.model_path('fake', models_dir=tmp_path))
    saved = zs.joblib.load(path)
    assert path.name == 'zeroshot_fake.joblib' and saved['tau'] == 0.05
    assert zs.predict_top3('topic7 word7', encoder=enc, D=saved['description_vectors'], tau=saved['tau']) == top
