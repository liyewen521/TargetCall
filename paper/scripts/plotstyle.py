#!/usr/bin/env python3
"""Shared style of the paper's data figures. Import it from the plotting script:

    from plotstyle import *
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(TEXT_IN, 1.5), sharey=True)
    ...
    legend_above(fig, axs[0])
    fig.subplots_adjust(left=0.06, right=0.995, top=0.75, bottom=0.25, wspace=0.08)
    save(fig, 'fig_overall')

Running this file draws a demonstration figure (demo.pdf) with the main patterns.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Output folder: $FIGS_DIR, else paper/figs next to the scripts folder.
FIGS = Path(os.environ.get('FIGS_DIR', Path(__file__).resolve().parent.parent/'figs'))

# Printed sizes: the paper's column and text widths in TeX points (read them from the template
# with \the\columnwidth and \the\textwidth; these are acmart sigconf's), and the two font sizes
# every figure uses: labels (titles, axes, ticks, legends) and in-plot annotations.
COL_PT, TEXT_PT = 241.1475, 506.295
COL_IN, TEXT_IN = COL_PT/72.27, TEXT_PT/72.27
LABEL_PT, ANNOT_PT = 7, 6

# Palette: blue is the baseline and red is ours, in every figure. Orange and purple are for
# further variants or parts (not green: it collides with orange and red for colour-blind
# readers). BLUES is for variants of one quantity, GRAY for unchanged parts.
BLUE, RED, ORANGE, PURPLE = '#1f77b4', '#d62728', '#ff7f0e', '#9467bd'
BLUES = ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd']
GRAY, LIGHT, BAND = '#b0b0b0', '#d9d9d9', '#ececec'
INK, INK2, EDGE = '#000000', '#404040', '#262626'
# Print-calibrated matte tokens matching assets/figstyle.tex 1-to-1 for four-way
# colour lock across TikZ diagrams, vector illustrations, plots, and takeaway boxes.
MATTE = dict(ours='#B1001C', ours_l='#F9D6D6', blue='#003776', blue_l='#9EC3E7',
             gold='#B07D00', gold_l='#FCE99B', purple='#5B3A8E', purple_l='#DCD0EE',
             green='#018F51', green_l='#E1EFD8', exist='#EBEBEB', muted='#666666')
FONT = 'Arial'                         # falls back to Liberation Sans / Arimo (metric-compatible)


def style():
    """Set the rcParams and return pyplot: a full black frame, a dashed light-gray y grid behind
    the marks, unframed legends, thin dark outlines on bars, embedded TrueType fonts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in (FONT, 'Liberation Sans', 'Arimo', 'DejaVu Sans') if f in have), 'sans-serif')
    plt.rcParams.update({
        'font.size': LABEL_PT, 'font.family': 'sans-serif', 'font.sans-serif': [font],
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': f'{font}:italic',
        'mathtext.bf': f'{font}:bold',
        'axes.titlesize': LABEL_PT, 'axes.titleweight': 'normal', 'axes.labelsize': LABEL_PT,
        'xtick.labelsize': LABEL_PT, 'ytick.labelsize': LABEL_PT, 'legend.fontsize': LABEL_PT,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': True, 'axes.spines.right': True,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRAY,
        'grid.linestyle': (0, (3, 3)), 'grid.linewidth': 0.5, 'axes.axisbelow': True,
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.handleheight': 0.8,
        'legend.handletextpad': 0.4, 'legend.columnspacing': 1.0, 'legend.borderaxespad': 0.2,
        'patch.linewidth': 0.4, 'patch.edgecolor': EDGE, 'patch.force_edgecolor': True,
        'hatch.color': EDGE, 'hatch.linewidth': 0.5,
        'lines.linewidth': 1.1, 'lines.markersize': 2.4,
        'pdf.fonttype': 42})
    return plt


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS/f'{name}.pdf')   # no bbox_inches='tight': the size must stay as printed


def gmean(xs) -> float:
    return float(np.exp(np.mean(np.log(xs))))


def baseline_line(ax, label='Baseline', at=1.0, horizontal=True):
    """The reference every panel shows: a dashed black line at 1.0 that enters the legend."""
    (ax.axhline if horizontal else ax.axvline)(at, color=INK, lw=0.8, ls='--', zorder=3, label=label)


def value_label(ax, x, y, text, bold=False, box=False):
    """A 6 pt value above a mark; box=True puts it on white where it crosses a grid line."""
    ax.annotate(text, (x, y), xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom',
                fontsize=ANNOT_PT, fontweight='bold' if bold else 'normal', zorder=5,
                bbox=dict(fc='white', ec='none', pad=0.4) if box else None)


def note(ax, x, y, text, **kw):
    """A 6 pt in-plot note on a white box, e.g. the name of a reference line."""
    ax.text(x, y, text, fontsize=ANNOT_PT, color=INK2, va='bottom',
            bbox=dict(fc='white', ec='none', pad=0.4), **kw)


def category_ticks(ax, xs, labels, rotate=40):
    """Categorical x axis: no tick marks; long label sets rotated and right-anchored."""
    if rotate:
        ax.set_xticks(xs, labels, rotation=rotate, ha='right', rotation_mode='anchor')
    else:
        ax.set_xticks(xs, labels)
    ax.tick_params(axis='x', length=0)


def grouped_bars(ax, labels, series, summary='Gmean', hatches=None, fmt='{:.2f}'):
    """Grouped bars over categories plus a summary group (the geometric mean) set apart on a
    gray band with wider bars and bold value labels. series = [(legend label, colour, values)];
    hatches[i] marks series i so that the bars also read in grayscale. Returns the x of the
    summary group."""
    n, m = len(series), len(labels)
    w = 0.84/n
    gx, gw = m + 0.85, min(0.72, 2.2/n)
    ax.axvspan(gx - n/2*gw - 0.1, gx + n/2*gw + 0.1, color=BAND, lw=0, zorder=0)
    for j, (label, col, vals) in enumerate(series):
        off = j - (n - 1)/2
        h = (hatches or [None]*n)[j]
        ax.bar(np.arange(m) + off*w, vals, width=w*0.9, color=col, hatch=h, label=label, zorder=2)
        ax.bar(gx + off*gw, gmean(vals), width=gw*0.92, color=col, hatch=h, zorder=2)
        value_label(ax, gx + off*gw, gmean(vals), fmt.format(gmean(vals)), bold=True)
    category_ticks(ax, np.append(np.arange(m), gx), list(labels) + [summary])
    ax.get_xticklabels()[-1].set_fontweight('bold')
    ax.set_xlim(-0.6, gx + n/2*gw + 0.15)
    return gx


def legend_above(fig, ax, extra=(), ncol=None, y=1.0, **kw):
    """One unframed legend for the figure, in a row above the panels. extra = [(handle, label)]."""
    h, l = ax.get_legend_handles_labels()
    h, l = h + [e[0] for e in extra], l + [e[1] for e in extra]
    return fig.legend(h, l, ncol=ncol or len(l), loc='upper center', bbox_to_anchor=(0.5, y), **kw)


def share_y(axs, ylabel):
    """Panels in a row share the y axis: tick labels and the axis label only on the first."""
    for ax in axs[1:]:
        ax.tick_params(labelleft=False)
    axs[0].set_ylabel(ylabel)


def demo():
    """A two-column strip: (a, b) normalized grouped bars with a summary group; (c) a sweep
    against an ideal; (d) a stacked breakdown."""
    rng = np.random.default_rng(1)
    names = ['ResNet', 'SSD', 'UNet', 'DeiT', 'BERT', 'DLRM']
    plt = style()
    fig, axs = plt.subplots(1, 4, figsize=(TEXT_IN, 1.5), gridspec_kw=dict(width_ratios=[1.5, 1.5, 1, 1]))
    for ax, title, lift in zip(axs[:2], ('(a) Throughput', '(b) Throughput per watt'), (0.22, 0.1)):
        series = [('Ours-A', ORANGE, 1 + lift + 0.05*rng.random(6)), ('Ours-B', PURPLE, 1 + lift/2 + 0.04*rng.random(6)),
                  ('Ours-C', RED, 1 + lift*0.9 + 0.06*rng.random(6))]
        grouped_bars(ax, names, series, hatches=[None, '///', None])
        baseline_line(ax, 'Baseline')
        ax.set_ylim(0.8, 1.4)
        ax.set_yticks([0.8, 1.0, 1.2, 1.4])
        ax.set_title(title)
    share_y(axs[:2], 'Norm. to baseline')
    ax = axs[2]
    xs = 2**np.arange(4, 13)
    for lab, col, mk, top in (('Ours-A', BLUES[3], 's', 1.30), ('Ours-C', BLUES[1], 'o', 1.14)):
        ax.plot(xs, 1 + (top - 1)/(1 + (96/xs)**2), color=col, marker=mk, zorder=3)
    ax.axhline(1.0, color=INK, lw=0.6)
    ax.axhline(1.14, color=INK2, lw=0.6, ls='--')
    note(ax, 18, 1.14 + 0.01, 'ideal')
    ax.set_xscale('log', base=2)
    ax.set_xticks([16, 256, 4096], ['16', '256', '4K'])
    ax.set_ylim(0.9, 1.4)
    ax.set_xlabel('Input size')
    ax.set_title('(c) Speedup')
    ax = axs[3]
    parts = [('Array', GRAY, [0.64, 0.56]), ('Buffer', BLUES[2], [0.33, 0.52]), ('Added', ORANGE, [0, 0.06])]
    bottom = np.zeros(2)
    for lab, col, v in parts:
        ax.bar([0, 1], v, bottom=bottom, width=0.6, color=col)
        bottom += v
    ax.axhline(1.0, color=INK, lw=0.8, ls='--')
    category_ticks(ax, [0, 1], ['Base', 'Ours'], rotate=0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.5)
    ax.set_title('(d) Energy/op')
    legend_above(fig, axs[0])
    fig.subplots_adjust(left=0.06, right=0.995, top=0.75, bottom=0.25, wspace=0.22)
    fig.savefig('demo.pdf')
    print('wrote demo.pdf, %.1f x %.1f pt' % (TEXT_PT, 1.5*72.27))


if __name__ == '__main__':
    demo()
