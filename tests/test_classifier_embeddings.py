"""Tests for model B (embeddings + logistic regression) with a FAKE encoder: no download, no
sentence-transformers needed."""

import hashlib

import numpy as np
import pytest

from sdg_classifier.models import embeddings as emb

DIM = 16


class FakeEncoder:
    """Deterministic 'embedding': a fixed random vector per word, averaged, then L2-normalised.
    Texts that share words get similar vectors, so a classifier can learn from them."""

    def __init__(self):
        self.calls = 0  # number of texts encoded

    @staticmethod
    def _word(w):
        seed = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=DIM)

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        self.calls += len(texts)
        v = np.array([np.mean([self._word(w) for w in t.lower().split()], axis=0) for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True) if normalize_embeddings else v


TOPICS = {2: ['food', 'farmers', 'crop'], 6: ['water', 'river', 'sanitation'],
          14: ['fish', 'marine', 'ocean'], 15: ['forest', 'species', 'biodiversity']}


def corpus(n=10, seed=0):
    rng = np.random.default_rng(seed)
    texts, y = [], []
    for sdg, words in TOPICS.items():
        for _ in range(n):
            texts.append(' '.join(rng.choice(words, 3)) + ' report')
            y.append(sdg)
    return texts, np.array(y)


def test_encode_returns_unit_vectors():
    X = emb.encode(FakeEncoder(), ['water river', 'forest species'])
    assert X.shape == (2, DIM) and X.dtype == np.float32
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-6)


def test_embed_cached_encodes_once_and_keeps_order(tmp_path):
    enc = FakeEncoder()
    ids, texts = ['a', 'b', 'c'], ['food crop', 'fish ocean', 'forest species']
    first = emb.embed_cached('fake', ids, texts, encoder=enc, cache_dir=tmp_path)
    assert enc.calls == 3 and (tmp_path / 'embeddings_fake.npy').exists()
    assert (tmp_path / 'embeddings_fake_ids.csv').exists()

    # all cached: nothing is encoded, any order is returned aligned to the ids asked for
    again = emb.embed_cached('fake', ['c', 'a'], ['forest species', 'food crop'], encoder=enc, cache_dir=tmp_path)
    assert enc.calls == 3 and np.array_equal(again, first[[2, 0]])

    # one new id: only it is encoded and appended
    more = emb.embed_cached('fake', ['a', 'd'], ['food crop', 'water river'], encoder=enc, cache_dir=tmp_path)
    assert enc.calls == 4 and np.array_equal(more[0], first[0])
    assert len(np.load(tmp_path / 'embeddings_fake.npy')) == 4


def test_embed_cached_rejects_misaligned_cache(tmp_path):
    emb.embed_cached('fake', ['a', 'b'], ['x y', 'y z'], encoder=FakeEncoder(), cache_dir=tmp_path)
    np.save(tmp_path / 'embeddings_fake.npy', np.zeros((5, DIM)))
    with pytest.raises(ValueError):
        emb.embed_cached('fake', ['a'], ['x y'], encoder=FakeEncoder(), cache_dir=tmp_path)


@pytest.fixture(scope='module')
def trained():
    enc = FakeEncoder()
    texts, y = corpus()
    clf = emb.fit_classifier(emb.encode(enc, texts), y, C=3)
    return enc, clf


def test_predict_top3_three_distinct_sorted_sdgs(trained):
    enc, clf = trained
    top = emb.predict_top3('marine fish ocean', encoder=enc, clf=clf)
    sdgs, probs = [s for s, _ in top], [p for _, p in top]
    assert len(top) == 3 and len(set(sdgs)) == 3
    assert all(isinstance(s, int) and 1 <= s <= 15 for s in sdgs)
    assert all(0 <= p <= 1 for p in probs) and probs == sorted(probs, reverse=True)
    assert sdgs[0] == 14


def test_predict_proba_15_columns(trained):
    enc, clf = trained
    p = emb.predict_proba_texts(['river water', 'crop food'], enc, clf)
    assert p.shape == (2, 15) and np.allclose(p.sum(axis=1), 1)
    assert p[0].argmax() + 1 == 6 and p[1].argmax() + 1 == 2


def test_tune_C_and_save_load(trained, tmp_path):
    enc, _ = trained
    texts, y = corpus()
    vtexts, vy = corpus(n=4, seed=1)
    best_C, clf, rows = emb.tune_C(emb.encode(enc, texts), y, emb.encode(enc, vtexts), vy, Cs=[0.3, 3])
    assert best_C in (0.3, 3) and [r['C'] for r in rows] == [0.3, 3] and clf.C == best_C
    path = emb.save_model(clf, 'fake', emb.model_path('fake', 'T0', models_dir=tmp_path))
    assert path.name == 'embed_lr_fake_T0.joblib'
    loaded = emb.joblib.load(path)
    assert loaded['encoder'] == 'fake'
    assert emb.predict_top3('forest', encoder=enc, clf=loaded['classifier']) == \
        emb.predict_top3('forest', encoder=enc, clf=clf)
