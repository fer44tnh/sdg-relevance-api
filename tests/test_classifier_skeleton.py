"""Part 2 skeleton: every module imports with only requirements.txt installed (no ML deps, no data)."""

import importlib

import pytest

MODULES = [
    'sdg_classifier',
    'sdg_classifier.data',
    'sdg_classifier.evaluate',
    'sdg_classifier.models',
    'sdg_classifier.models.tfidf',
    'sdg_classifier.models.embeddings',
    'sdg_classifier.models.zeroshot',
    'sdg_classifier.models.setfit_model',
    'sdg_classifier.models.local_llm',
]


@pytest.mark.parametrize('name', MODULES)
def test_module_imports_and_has_docstring(name):
    module = importlib.import_module(name)
    assert module.__doc__ and module.__doc__.strip()
