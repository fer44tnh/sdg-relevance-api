"""Version the /predict model with the MLflow Model Registry.

    # register the trained model A as a new version and make it the production version
    python scripts/model_registry.py register models/tfidf_lr.joblib \
        --metrics results/part2/metrics_tfidf_T0.json --promote

    python scripts/model_registry.py list                 # versions and their aliases
    python scripts/model_registry.py promote 2            # roll back / forward: 'production' -> version 2

The API serves the production version when started with
    SDG_CLASSIFIER_MODEL_URI=models:/sdg-classifier@production
and reads the same tracking store (MLFLOW_TRACKING_URI). Restart the API after a promotion.
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mlops import registry  # noqa: E402

DEFAULT_URI = f'sqlite:///{REPO_ROOT / "mlflow.db"}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tracking-uri', default=os.environ.get('MLFLOW_TRACKING_URI') or DEFAULT_URI)
    ap.add_argument('--name', default=registry.MODEL_NAME)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('register', help='log a joblib model as a new version')
    r.add_argument('model_path', type=Path)
    r.add_argument('--metrics', type=Path, help='metrics JSON from scripts/run_classifier.py to attach')
    r.add_argument('--promote', action='store_true', help=f"also point '{registry.DEFAULT_ALIAS}' at it")
    p = sub.add_parser('promote', help='point an alias at a version')
    p.add_argument('version', type=int)
    p.add_argument('--alias', default=registry.DEFAULT_ALIAS)
    sub.add_parser('list', help='list versions and aliases')
    args = ap.parse_args(argv)

    import mlflow
    mlflow.set_tracking_uri(args.tracking_uri)
    if args.cmd == 'register':
        v = registry.register(args.model_path, args.metrics, name=args.name,
                              alias=registry.DEFAULT_ALIAS if args.promote else None)
        print(f'registered {args.name} version {v}' + (f" ('{registry.DEFAULT_ALIAS}')" if args.promote else ''))
    elif args.cmd == 'promote':
        registry.promote(args.version, alias=args.alias, name=args.name)
        print(f"'{args.alias}' -> {args.name} version {args.version}. Restart the API to serve it.")
    else:
        for v, aliases, run_id in registry.versions(args.name):
            print(f'v{v}  {", ".join(aliases) or "-":<12} run {run_id}')


if __name__ == '__main__':
    main()
