"""Tests for model D (SetFit): our few-shot sampling and predict wrapper, with a MOCKED trainer and a fake
model. No setfit, no datasets, no download needed."""

import numpy as np
import pandas as pd
import pytest

from sdg_classifier.models import setfit_model as sf


def toy_train(per_sdg=None):
    """Every SDG has 40 rows except SDG 12, which has 5 (fewer than N)."""
    per_sdg = per_sdg or {k: (5 if k == 12 else 40) for k in range(1, 16)}
    rows = [{'text_id': f'{k}_{i}', 'sdg': k, 'text': f'text {k} {i}', 'agreement': 1.0}
            for k, n in per_sdg.items() for i in range(n)]
    return pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)


def test_sample_is_stratified_and_capped():
    few = sf.sample_few_shot(toy_train(), 16)
    counts = few['sdg'].value_counts()
    assert counts[12] == 5 and all(counts[k] == 16 for k in range(1, 16) if k != 12)
    assert few['text_id'].is_unique


def test_sample_is_reproducible_and_nested():
    train = toy_train()
    a, b = sf.sample_few_shot(train, 8), sf.sample_few_shot(train, 8)
    assert a['text_id'].tolist() == b['text_id'].tolist()                     # same seed -> same sample
    s8, s16, s32 = (set(sf.sample_few_shot(train, n)['text_id']) for n in (8, 16, 32))
    assert s8 < s16 < s32                                                        # nested across N
    assert set(sf.sample_few_shot(train, 8, seed=1)['text_id']) != s8            # seed matters


class FakeHead:
    def __init__(self, classes):
        self.classes_ = np.array(classes)


class FakeSetFitModel:
    """Scores the SDG whose number appears in the text; the head knows only `classes`."""

    def __init__(self, classes=(2, 6, 9, 13)):
        self.model_head = FakeHead(classes)

    def predict_proba(self, texts, batch_size=32, as_numpy=False):
        out = np.full((len(texts), len(self.model_head.classes_)), 0.1)
        for i, t in enumerate(texts):
            for j, k in enumerate(self.model_head.classes_):
                if f'sdg{k} ' in t + ' ':
                    out[i, j] = 1.0
        return out / out.sum(axis=1, keepdims=True)


def test_predict_proba_maps_head_classes_to_15_columns():
    p = sf.predict_proba_sdg(FakeSetFitModel(), ['about sdg9', 'about sdg13'])
    assert p.shape == (2, 15) and np.allclose(p.sum(axis=1), 1)
    assert p[0].argmax() + 1 == 9 and p[1].argmax() + 1 == 13
    assert (p[:, [k - 1 for k in range(1, 16) if k not in (2, 6, 9, 13)]] == 0).all()


def test_predict_top3_three_distinct_sorted_sdgs():
    top = sf.predict_top3('about sdg6', model=FakeSetFitModel())
    sdgs, probs = [s for s, _ in top], [p for _, p in top]
    assert len(top) == 3 and len(set(sdgs)) == 3 and sdgs[0] == 6
    assert all(isinstance(s, int) and 1 <= s <= 15 for s in sdgs)
    assert all(0 <= p <= 1 for p in probs) and probs == sorted(probs, reverse=True)
    assert sdgs[1:] == [2, 9]  # remaining head classes tie -> lower SDG numbers first


def test_train_passes_data_and_settings_to_the_trainer():
    seen = {}

    class MockDataset:
        @staticmethod
        def from_dict(d):
            seen['data'] = d
            return 'dataset'

    class MockTrainer:
        def __init__(self, model, args, train_dataset):
            seen.update(model=model, args=args, train_dataset=train_dataset)

        def train(self):
            seen['trained'] = True

    model = object()
    out = sf.train(model, ['a', 'b'], np.array([3, 7]), num_iterations=5, trainer_cls=MockTrainer,
                   dataset_cls=MockDataset, args_cls=dict)
    assert out is model and seen['trained'] and seen['train_dataset'] == 'dataset'
    assert seen['data'] == {'text': ['a', 'b'], 'label': [3, 7]}
    assert seen['args']['num_iterations'] == 5 and seen['args']['seed'] == 42
    assert 'setfit_checkpoints' in seen['args']['output_dir']
    assert seen['args']['batch_size'] == sf.BATCH_SIZE and seen['args']['max_length'] == 256


@pytest.mark.parametrize('n', [8, 16])
def test_model_dir_name(n, tmp_path):
    assert sf.model_dir('bge_small', n, models_dir=tmp_path).name == f'setfit_bge_small_N{n}'
