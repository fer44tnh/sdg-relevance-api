"""Plots built from files in results/part2. matplotlib (requirements-ml.txt) is imported only when plotting.

plot_learning_curve writes a PNG (used by scripts/). The notebook functions below (plot_f1_vs_time,
plot_band_bars, plot_heatmaps, plot_confusion, plot_reliability) take tables from report.py and RETURN a
matplotlib Figure without touching pyplot's global state; the notebook displays it, nothing is saved.

Colours: one blue for single-series marks; an ordinal blue ramp for agreement bands (high -> dark); the
sequential blue ramp for heatmaps; at most three categorical hues (blue, orange, aqua) for the reliability
diagram, which also has a legend and a table view in the notebook.
"""

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE = '#257de0'
SERIES = ['#257de0', '#f47230', '#00b894']                                   # categorical slots 1-3
BAND_COLORS = {'unanimous': '#0f4a96', 'clear': '#257de0', 'narrow': '#84b9f3'}  # ordinal: steps 650 / 450 / 250
BLUE_RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']   # steps 100-700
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


# ---------------------------------------------------------------- notebook figures (return a Figure)

def _figure(width, height, nrows=1, ncols=1, **kw):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), dpi=110, layout='constrained')
    return fig, fig.subplots(nrows, ncols, squeeze=False, **kw)


def _style(ax, grid='y'):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def _title(ax, text):
    ax.set_title(text, loc='left', color=INK, fontsize=11)


def plot_f1_vs_time(panels):
    """Macro-F1 (95% CI) against seconds per 1,000 texts (log x), one labelled point per model.
    panels: [(title, main_table DataFrame)]. Models without a timing are left out."""
    fig, axes = _figure(6.4 * len(panels), 4.6, 1, len(panels), sharey=True)   # wide enough that labels clear the 1,000 s points
    for ax, (title, df) in zip(axes[0], panels):
        d = df[df['sec_per_1000'].notna()]
        err = [d['macro_f1'] - d['macro_f1_lo'], d['macro_f1_hi'] - d['macro_f1']]
        ax.errorbar(d['sec_per_1000'], d['macro_f1'], yerr=err, fmt='o', color=BLUE, ms=8, mec='white', mew=1.5,
                    elinewidth=1.5, zorder=3)
        for _, r in d.iterrows():
            right = r['sec_per_1000'] < 1000
            ax.annotate(f"{r['model']}  {r['macro_f1']:.3f}", (r['sec_per_1000'], r['macro_f1']),
                        xytext=(9 if right else -9, 0), textcoords='offset points', ha='left' if right else 'right',
                        va='center', fontsize=8.5, color=INK)
        ax.set_xscale('log')
        ax.set_xlim(0.05, 3e4)
        ticks = [0.1, 1, 10, 100, 1000, 10000]
        ax.set_xticks(ticks, ['0.1', '1', '10', '100', '1,000', '10,000'])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel('Seconds per 1,000 texts on this CPU (log scale)', color=INK_2, fontsize=9)
        _style(ax, grid='both')
        _title(ax, title)
    axes[0][0].set_ylabel('Macro-F1 (95% CI)', color=INK_2, fontsize=9)
    return fig


def plot_band_bars(panels):
    """Grouped bars: macro-F1 (95% CI) per agreement band (bars) for each model (groups).
    panels: [(title, band_table DataFrame)]."""
    widths = [d['key'].nunique() for _, d in panels]
    fig, axes = _figure(2.0 * sum(widths) + 1, 4.4, 1, len(panels), sharey=True, gridspec_kw={'width_ratios': widths})
    for ax, (title, df) in zip(axes[0], panels):
        keys = list(dict.fromkeys(df['key']))
        labels = [df.loc[df['key'] == k, 'model'].iloc[0].replace(': ', ':\n', 1) for k in keys]
        w = 0.26
        for j, band in enumerate(BAND_COLORS):
            d = df[df['band'] == band].set_index('key').reindex(keys)
            x = np.arange(len(keys)) + (j - 1) * (w + 0.02)
            n = int(d['n'].iloc[0])
            ax.bar(x, d['macro_f1'], width=w, color=BAND_COLORS[band], label=f'{band} (n={n:,})', zorder=2)
            ax.errorbar(x, d['macro_f1'], yerr=[d['macro_f1'] - d['macro_f1_lo'], d['macro_f1_hi'] - d['macro_f1']],
                        fmt='none', ecolor=INK, elinewidth=1, zorder=3)
        ax.set_xticks(np.arange(len(keys)), labels, fontsize=8.5)
        ax.set_ylim(0, 1)
        _style(ax)
        _title(ax, title)
        ax.legend(frameon=False, fontsize=8, loc='upper right', title='agreement band', title_fontsize=8,
                  labelcolor=INK)
    axes[0][0].set_ylabel('Macro-F1 (95% CI)', color=INK_2, fontsize=9)
    return fig


def _blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('blue_ramp', BLUE_RAMP)


def plot_heatmaps(panels):
    """Per-SDG F1 heatmaps (models x SDG 1-15), one panel per (title, DataFrame), shared 0-1 colour scale."""
    heights = [len(d) for _, d in panels]
    fig, axes = _figure(10, 0.42 * sum(heights) + 1.4 * len(panels), len(panels), 1,
                        gridspec_kw={'height_ratios': heights})
    cmap = _blue_cmap()
    for ax, (title, df) in zip(axes[:, 0], panels):
        im = ax.imshow(df.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=1, aspect='auto')
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.iat[i, j]
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5, color='white' if v >= 0.55 else INK)
        ax.set_xticks(range(df.shape[1]), [str(c) for c in df.columns])
        ax.set_yticks(range(df.shape[0]), list(df.index))
        ax.set_xlabel('SDG', color=INK_2, fontsize=9)
        ax.tick_params(colors=INK_2, length=0, labelsize=8.5)
        for s in ax.spines.values():
            s.set_visible(False)
        _title(ax, title)
    fig.colorbar(im, ax=list(axes[:, 0]), shrink=0.8, label='F1').outline.set_visible(False)
    return fig


def plot_confusion(cm, title):
    """Confusion matrix: colour = share of the true SDG's excerpts (row-normalised), text = count (zeros blank)."""
    counts = cm.to_numpy(dtype=float)
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, axes = _figure(8.6, 7.4)
    ax = axes[0][0]
    im = ax.imshow(np.ma.masked_where(counts == 0, share), cmap=_blue_cmap(), vmin=0, vmax=1)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            if counts[i, j]:
                ax.text(j, i, f'{int(counts[i, j])}', ha='center', va='center', fontsize=7,
                        color='white' if share[i, j] >= 0.45 else INK)
    ax.set_xticks(range(counts.shape[1]), [str(c) for c in cm.columns], rotation=0)
    ax.set_yticks(range(counts.shape[0]), [str(r) for r in cm.index])
    ax.set_xlabel('Predicted SDG', color=INK_2, fontsize=9)
    ax.set_ylabel('True SDG', color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, length=0, labelsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Share of the true SDG's excerpts").outline.set_visible(False)
    return fig


def plot_reliability(tables, title, min_n=10):
    """Reliability diagram: accuracy vs mean top-1 probability per bin (top), share of texts per bin (bottom).
    tables: {label: report.reliability_frame DataFrame}; at most three models (three categorical colours).
    Bins with fewer than min_n texts are not drawn in the top panel (their accuracy is too noisy)."""
    if len(tables) > len(SERIES):
        raise ValueError(f'at most {len(SERIES)} models per reliability diagram')
    fig, axes = _figure(6.4, 6.2, 2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    top, bottom = axes[0][0], axes[1][0]
    top.plot([0, 1], [0, 1], color=AXIS, lw=1, ls='--', zorder=1, label='perfect calibration')
    bw = 0.1 / (len(tables) + 1)
    for i, ((label, df), color) in enumerate(zip(tables.items(), SERIES)):
        d = df[df['n'] >= max(min_n, 1)]
        top.plot(d['mean_confidence'], d['accuracy'], color=color, lw=2, marker='o', ms=6, mec='white', mew=1.2,
                 label=label, zorder=3)
        centers = (df['bin_low'] + df['bin_high']) / 2
        bottom.bar(centers + (i - (len(tables) - 1) / 2) * bw, df['share_of_texts'], width=bw * 0.9, color=color,
                   zorder=2)
    top.set_xlim(0, 1)
    top.set_ylim(0, 1)
    top.set_ylabel(f'Accuracy in bin (bins with >= {min_n} texts)', color=INK_2, fontsize=9)
    bottom.set_ylabel('Share of\ntexts', color=INK_2, fontsize=9)
    bottom.set_xlabel('Top-1 probability (10 equal-width bins)', color=INK_2, fontsize=9)
    for ax in (top, bottom):
        _style(ax, grid='both' if ax is top else 'y')
    _title(top, title)
    top.legend(frameon=False, fontsize=8.5, loc='upper left', labelcolor=INK)
    return fig