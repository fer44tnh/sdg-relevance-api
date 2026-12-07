"""Render the Part 2 README figure from results/part2/ (no training, no data/, no models/).

Usage (from the repo root, needs matplotlib from requirements-ml.txt):
    python scripts/make_readme_figures.py

Writes results/part2/f1_vs_time.png: macro-F1 [95% CI] against CPU seconds per 1,000 texts,
full test set (models A-D) and 300-excerpt subset (models A-E) side by side.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sdg_classifier import plots as P          # noqa: E402
from sdg_classifier import report as R         # noqa: E402


def main(results_dir=R.RESULTS_DIR):
    full, sub = R.main_table(R.FULL_TEST, results_dir), R.main_table(R.SUBSET, results_dir)
    n_test = R.load_json('data_summary.json', results_dir)['per_split']['test']['excerpts']
    fig = P.plot_f1_vs_time([(f'Full test set ({n_test:,} excerpts): A-D', full),
                             ('300-excerpt subset: A-E', sub)])
    out = Path(results_dir) / 'f1_vs_time.png'
    fig.savefig(out, dpi=150)
    print(f'wrote {out}')
    return out


if __name__ == '__main__':
    main()
