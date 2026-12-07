"""Model versioning for /predict with the MLflow Model Registry.

    register(model_path, metrics_file)   log the trained model and its test metrics, create a new version
    promote(version, alias)              point an alias (default 'production') at a version
    load(uri)                            load a model from 'models:/<name>@<alias>' or 'models:/<name>/<version>'

The API serves whatever version carries the 'production' alias when SDG_CLASSIFIER_MODEL_URI is set to
'models:/sdg-classifier@production'. Rolling back is moving the alias to an earlier version and restarting
the API; no file is copied or renamed.
"""

import json
import re
from pathlib import Path

MODEL_NAME = 'sdg-classifier'
DEFAULT_ALIAS = 'production'
URI_RE = re.compile(r'^models:/(?P<name>[^/@]+)(?:@(?P<alias>[^/]+)|/(?P<version>\d+))$')


def register(model_path, metrics_file=None, name=MODEL_NAME, experiment='part2-sdg-classifier', alias=None):
    """Log a joblib scikit-learn text pipeline as a new registered version. Returns the version number."""
    import joblib
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    model_path = Path(model_path)
    model = joblib.load(model_path)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f'register_{model_path.stem}') as run:
        mlflow.set_tags({'part': '2', 'stage': 'registration', 'source_model_file': model_path.name})
        if metrics_file:
            d = json.loads(Path(metrics_file).read_text(encoding='utf-8'))
            overall = d.get('overall', {})
            mlflow.log_metrics({m: overall[m] for m in ('macro_f1', 'accuracy', 'top3_accuracy')
                                if isinstance(overall.get(m), (int, float))})
            mlflow.log_artifact(str(metrics_file), artifact_path='results')
        # Input: a list of raw texts. Output: one probability per SDG the model knows (classes_ order).
        example = ['Access to clean drinking water in rural villages']
        signature = infer_signature(example, model.predict_proba(example))
        info = mlflow.sklearn.log_model(model, name='model', registered_model_name=name, signature=signature,
                                        pyfunc_predict_fn='predict_proba')
    version = int(info.registered_model_version)
    if alias:
        promote(version, alias=alias, name=name)
    return version


def promote(version, alias=DEFAULT_ALIAS, name=MODEL_NAME):
    """Point `alias` at `version` (also used to roll back)."""
    import mlflow

    mlflow.MlflowClient().set_registered_model_alias(name, alias, str(version))


def versions(name=MODEL_NAME):
    """[(version, aliases, run_id)], newest first."""
    import mlflow

    client = mlflow.MlflowClient()
    # search_model_versions does not fill in aliases, so read each version
    out = []
    for v in client.search_model_versions(f"name = '{name}'"):
        full = client.get_model_version(name, v.version)
        out.append((int(full.version), list(full.aliases or []), full.run_id))
    return sorted(out, reverse=True)


def resolve(uri):
    """'models:/name@alias' -> (name, version number). Raises ValueError for anything else."""
    import mlflow

    m = URI_RE.match(uri or '')
    if not m:
        raise ValueError(f"not a registry URI: {uri!r}; expected 'models:/<name>@<alias>' or 'models:/<name>/<version>'")
    if m['version']:
        return m['name'], int(m['version'])
    mv = mlflow.MlflowClient().get_model_version_by_alias(m['name'], m['alias'])
    return m['name'], int(mv.version)


def load(uri):
    """(model, 'name/vN'): the scikit-learn pipeline behind a registry URI, and the version it resolved to."""
    import mlflow.sklearn

    name, version = resolve(uri)
    # Load the resolved version, not the alias, so the reported version is the one actually loaded
    # even if the alias moves while the API starts.
    return mlflow.sklearn.load_model(f'models:/{name}/{version}'), f'{name}/v{version}'
