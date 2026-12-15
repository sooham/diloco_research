"""Regenerate the threshold and endpoint plots using the public CSVs only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT.parent
INK, MUTED, GRID = '#162b43', '#455c70', '#dbe4ea'
TEAL, VIOLET, ORANGE = '#067868', '#6545a0', '#bd540d'
SEEDS = ('202', '303', '404')
SCREENS = (('B', '150M', 'stress_b_150m'), ('C', '400M', 'stress_c_400m'))


def rows(folder, table):
    with (REPORTS / folder / (table + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def screen(phase, folder):
    data = {r['slot']: r for r in rows(folder, 'to_q') if r['interval'] == '200'}
    baseline = phase + '3'
    ref = data[baseline]
    target = json.loads((REPORTS / folder / 'protocol' / f'{phase}-Q.json').read_text())['q']
    matched = {r['slot']: r for r in rows(folder, 'reference_loss') if r['reference'] == baseline}
    output = []
    for suffix in ('6', '9'):
        slot = phase + suffix
        observed, match = data[slot], matched[slot]
        assert observed['best_reference'] == baseline and observed['complete_references'] == 'True'
        assert ref['loss'] == match['reference_loss'] and float(match['first_match_loss']) <= float(ref['loss'])
        assert float(observed['loss']) <= target
        output.append([1 - float(observed['ratio_vs_available']), 1 - float(match['training_ratio'])])
    return target, float(ref['loss']), output


def paired(phase):
    pairs = []
    for seed in SEEDS:
        def gap(table, field):
            values = {r['slot']: float(r[field]) for r in rows('stress_d', table)
                      if r['seed'] == seed and r['slot'].startswith(phase) and r['status'] == 'attained'}
            assert len(values) == 4
            return values[phase + '9'] - values[phase + '3']
        first = gap('endpoints', 'preceding_loss')
        second = gap('endpoints', 'loss')
        holdout = gap('holdout', 'loss')
        ratio, = (r for r in rows('stress_d', 'ratios')
                  if r['seed'] == seed and r['reference'].endswith(phase + '3'))
        assert math.isclose(second, float(ratio['monitor_gap']))
        pairs.append([first, second, holdout])
    return pairs


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, linewidth=0.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=7, labelcolor=MUTED)


def render():
    plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK,
                         'font.family': 'DejaVu Sans', 'axes.titleweight': 'bold'})
    fig, panels = plt.subplots(2, 2, figsize=(12, 10))
    fig.subplots_adjust(top=.809, bottom=.125, left=.099, right=.967, hspace=.98, wspace=.19)
    title = dict(fontsize=16, fontweight='bold')
    fig.text(.048, .956, 'A shared loss threshold can hide a quality gap', fontsize=22, weight='bold')
    fig.text(.048, .921, 'English C4   /   Combined and full DiLoCo both synchronize every 200 updates. '
             'Costs include each method’s second qualifying observation.', color=MUTED)
    fig.text(.048, .868, 'B and C    How much modeled training transfer did each mask save?', **title)
    fig.text(.048, .461, 'D    The gap was already visible on the monitor set', **title)
    fig.text(.048, .431, '50% coverage minus full DiLoCo. Positive differences indicate higher loss '
             'for the combined model. Labels show the three-seed mean.', color=MUTED)
    for col, (phase, scale, folder) in enumerate(SCREENS):
        q, ref_loss, savings = screen(phase, folder)
        top, bottom = panels[:, col]
        style(top)
        top.set_title(f'{scale}    Q = {q:.4f}   ·   DiLoCo qualified at {ref_loss:.4f}', fontsize=12, pad=11)
        top.set_ylim(0, .415)
        top.set_yticks([0, .1, .2, .3, .4])
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.axhline(.2, color=INK, dashes=(3, 3), linewidth=1.2)
        for i, (color, label) in enumerate(((TEAL, 'Two observations at Q or better'),
                                          (VIOLET, 'First observation matching DiLoCo’s qualifying loss'))):
            bars = top.bar([x + (i - .5) * .34 for x in range(2)], [arm[i] for arm in savings],
                           color=color, width=.30, label=label)
            for b in bars:
                top.text(b.get_x() + b.get_width()/2, b.get_height() - .016, f'{b.get_height():.1%}',
                         ha='center', va='top', weight='bold', color='white')
        top.set_xticks([0, 1], [f'75% mask  ·  {phase}6' + ('*' if col else ''), f'50% mask  ·  {phase}9'])
        style(bottom)
        bottom.set_title(scale, fontsize=13, pad=7)
        bottom.set_ylim(-.035, .145)
        bottom.set_yticks([-.03, 0, .03, .06, .09, .12])
        bottom.set_xlim(-.26, 2.26)
        bottom.axhline(0, color=INK, lw=1.)
        pairs = paired(phase)
        for seed, gaps, color, marker in zip(SEEDS, pairs, [TEAL, VIOLET, ORANGE], ['o', 's', '^']):
            bottom.plot(range(3), gaps, color=color, lw=1.6, marker=marker, markersize=7,
                        alpha=.88, label=f'Seed {seed}')
        for x, triple in enumerate(zip(*pairs)):
            bottom.text(x, max(triple) + .011, f'{mean(triple):+.4f}', color=INK, ha='center', weight='bold')
        bottom.set_xticks([0, 1, 2], ['First qualifying\nmonitor', 'Second qualifying\nmonitor', 'Holdout at\nsecond step'])
        if not col:
            top.set_ylabel('Modeled training savings')
            bottom.set_ylabel('Loss gap  ·  nats per token')
        print(scale, 'savings at Q and match', savings, 'mean gaps', list(map(mean, zip(*pairs))))
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc='center', bbox_to_anchor=(.51, .506),
               frameon=False, ncol=2)
    fig.legend(*panels[1, 0].get_legend_handles_labels(), loc='center', bbox_to_anchor=(.51, .052),
               frameon=False, ncol=3)
    fig.text(.048, .013, '* C6 has a supervision gap. Top panels use seed 101. The dashed line marks '
             '20% savings. Physical link traffic was unmeasured.',
             color=MUTED, fontsize=9.5)
    fig.savefig(ROOT / 'isovalidation.png', dpi=165, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    render()
