"""Settings: paths, model, and the OpenAI client.

The API key is read from a `.env` file at the repo root (see `.env.example`)
or from the OPENAI_API_KEY environment variable. It is never stored in the code.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

# The repo root is the folder above this file's folder (sdg_api/ -> repo root).
# In the notebook this was find_repo_root(); in a package the location is fixed.
REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / 'prompts'

MODEL = 'gpt-4.1-2025-04-14'           # dated snapshot, so results are reproducible
PROMPT_FILE = 'judge/no_exp_no_desc_v3.txt'

with open(PROMPTS_DIR / 'sdg_description.json', encoding='utf-8') as f:
    SDG_DESCRIPTIONS = json.load(f)
VALID_SDGS = sorted(int(k) for k in SDG_DESCRIPTIONS)

# --- /predict: the Part 2 multi-class classifier (model A, TF-IDF + logistic regression) -----------
# A scikit-learn text pipeline saved with joblib (raw text in, predict_proba out), as written by
# `python scripts/run_classifier.py --model tfidf`. Override with the SDG_CLASSIFIER_MODEL_PATH
# environment variable. Only point it at files you trust: joblib files are pickles and run code on load.
CLASSIFIER_MODEL_PATH = Path(os.environ.get('SDG_CLASSIFIER_MODEL_PATH') or REPO_ROOT / 'models' / 'tfidf_lr.joblib')

# Optional: serve a version from the MLflow Model Registry instead of the file above, e.g.
# SDG_CLASSIFIER_MODEL_URI=models:/sdg-classifier@production (with MLFLOW_TRACKING_URI pointing at the server).
# When set, it takes precedence over SDG_CLASSIFIER_MODEL_PATH. See mlops/registry.py.
CLASSIFIER_MODEL_URI = os.environ.get('SDG_CLASSIFIER_MODEL_URI') or None

# Longer texts are cut to this many characters and the response carries a warning.
# For scale: OSDG excerpts, which the model was trained on, are 301-1,297 characters.
MAX_PREDICT_CHARS = 5000


@lru_cache(maxsize=1)
def get_client():
    """Create the OpenAI client the first time it is needed (not at import),
    so the tests and the /health endpoint work without any key."""
    from openai import OpenAI

    key = dotenv_values(REPO_ROOT / '.env').get('OPENAI_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('No OpenAI key found. Copy .env.example to .env and add your own key.')
    return OpenAI(api_key=key)
