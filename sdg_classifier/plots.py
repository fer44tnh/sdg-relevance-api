"""Plots built from files in results/part2. matplotlib (requirements-ml.txt) is imported only when plotting."""

from pathlib import Path

import pandas as pd

INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
METHODS = {'setfit': ('SetFit (fine-tuned)', '#257de0', -1),
           'frozen_encoder_lr': ('Logistic regression, frozen encoder*', '#f47230', 1)}
REF_LABELS = {'tfidf': 'A: TF-IDF, all 18,033', 'embed': 'B: bge-small + LR, all 18,033',
              'zeroshot': 'C: zero-shot, no labels'}


def plot_learning_curve(csv_path, references=None, png_path=None):
    """Test macro-F1 (95% CI) vs labelled excerpts per SDG, one series per method, with other models'
    macro-F1 ({model_name: value or None}) as grey reference lines. Returns the PNG path."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    png_path = Path(png_path) if png_path else Path(csv_path).with_suffix('.png')
    ns = sorted(df['n_per_sdg'].unique())
    lo, hi = min(ns) / 1.6, max(ns) * 1.6
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.set_xscale('log', base=2)

    refs = sorted(((v, k) for k, v in (references or {}).items() if v is not None), reverse=True)
    for i, (value, name) in enumerate(refs):
        ax.axhline(value, color=AXIS, lw=1, zorder=1)
        close_above = i > 0 and refs[i - 1][0] - value < 0.04   # put the label under the line if one sits just above
        label = REF_LABELS.get(name.split('_')[0], name)
        ax.annotate(f'{label} ({value:.3f})', (1, value), xycoords=('axes fraction', 'data'),
                    xytext=(-4, -4 if close_above else 4), textcoords='offset points', ha='right',
                    va='top' if close_above else 'bottom', fontsize=8.5, color=INK_2)
    for method, (label, color, side) in METHODS.items():
        d = df[df['method'] == method].sort_values('n_per_sdg')
        if d.empty:
            continue
        x = d['n_per_sdg'] * (1 + 0.04 * side)                  # small offset so the two CIs do not overlap
        err = [d['macro_f1'] - d['macro_f1_ci_low'], d['macro_f1_ci_high'] - d['macro_f1']]
        ax.errorbar(x, d['macro_f1'], yerr=err, color=color, lw=2, elinewidth=1.5, marker='o', ms=9, mec='white',
                    mew=2, label=label, zorder=3)
        last = d.iloc[-1]
        ax.annotate(f"{last['macro_f1']:.3f}", (x.iloc[-1], last['macro_f1']), xytext=(9 * side, 0),
                    textcoords='offset points', ha='left' if side > 0 else 'right', va='center', fontsize=9, color=INK)

    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel('Labelled training excerpts per SDG (log scale)', color=INK_2)
    ax.set_ylabel('Test macro-F1 (95% CI)', color=INK_2)
    ax.set_title('SetFit: test macro-F1 vs training excerpts per SDG', loc='left', color=INK, fontsize=12)
    ax.grid(axis='y', color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.legend(frameon=False, loc='lower left', fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, '* its C is tuned on the full validation set, which SetFit does not use. One few-shot sample (seed 42).',
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(png_path)
    plt.close(fig)
    return png_path
