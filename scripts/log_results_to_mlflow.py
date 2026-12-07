"""Log every evaluation result in results/ to MLflow (no model or API call is re-run).

    python scripts/log_results_to_mlflow.py                  # local store: ./mlflow.db and ./mlartifacts
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/log_results_to_mlflow.py   # a running server
    mlflow ui --backend-store-uri sqlite:///mlflow.db        # then open http://127.0.0.1:5000

Creates two experiments: part1-llm-judge (prompt variants of the GPT-4.1 judge) and part2-sdg-classifier
(models A-E and the training-threshold versions T0-T3). Safe to re-run: files already logged are skipped,
unless --replace is given.
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mlops import tracking  # noqa: E402

DEFAULT_URI = f'sqlite:///{REPO_ROOT / "mlflow.db"}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=REPO_ROOT / 'results', type=Path)
    ap.add_argument('--tracking-uri', default=os.environ.get('MLFLOW_TRACKING_URI') or DEFAULT_URI)
    ap.add_argument('--replace', action='store_true', help='re-log files that are already logged')
    args = ap.parse_args(argv)

    import mlflow
    mlflow.set_tracking_uri(args.tracking_uri)
    for experiment, runs in ((tracking.PART1_EXPERIMENT, tracking.part1_runs(args.results)),
                             (tracking.PART2_EXPERIMENT, tracking.part2_runs(args.results))):
        logged, skipped = tracking.log_runs(runs, experiment, replace=args.replace)
        print(f'{experiment}: {len(logged)} logged, {len(skipped)} already there')
    print(f'Tracking store: {args.tracking_uri}')


if __name__ == '__main__':
    main()
