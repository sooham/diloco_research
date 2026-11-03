"""Render stored confirmation observations; never train or change analysis.

Use an isolated plotting environment with plotting-requirements.txt after
measured experiments finish. API references:
https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html
https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from review_checks import crossing as first_crossing

HERE = Path(__file__).resolve().parent
COLORS = {'D8': '#0072b2',
          'D32': '#009e73', 'C8': '#e69f00', 'C32': '#d55e00'}
STYLES = {1: '-', 2: '--', 3: ':'}
AXES = {
    'application_bytes': ('Measured application-protocol communication (GB, log scale)', 1e9),
    'training_target_exposures': ('Training target exposures (millions of bytes)', 1e6),
    'estimated_total_flops': ('Estimated training + monitor-evaluation compute (TFLOPs)', 1e12),
    'elapsed_seconds': ('Elapsed laptop time through evaluation (minutes)', 60),
}


def render():
    rows = [json.loads(p.read_text()) for p in sorted((HERE / 'results').glob('*.json'))]
    frozen = json.loads((HERE/'freeze.json').read_text())
    rows += [json.loads((HERE.parents[1]/b['path']).read_text()) for b in frozen['baseline_files']]
    assert len(rows) == 12 and all(r['status'] == 'complete' for r in rows)
    q = json.loads((HERE.parent / 'phase4/quality_target.json').read_text())['Q_nats_per_target_byte']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.hashsalt': 'osp-diloco-phase5-flops'})
    destination = HERE / 'figures'
    destination.mkdir(exist_ok=True)
    for key, (label, divisor) in AXES.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
        for run in rows:
            arm, seed = run['config']['arm'], run['config']['seed']
            points = run['evaluations']
            get_x = lambda e: (e['communication']['application_bytes'] if key == 'application_bytes' else e[key]) / divisor
            x, y = [get_x(e) for e in points], [e['loss'] for e in points]
            reached = first_crossing(run)
            for ax in axes:
                ax.plot(x, y, color=COLORS[arm], linestyle=STYLES[seed], linewidth=1.5, alpha=.9)
                if reached:
                    ax.scatter([get_x(reached)], [reached['loss']], color=COLORS[arm], s=28, zorder=4)
                else:
                    ax.scatter([x[-1]], [y[-1]], color=COLORS[arm], marker='x', s=45, zorder=4)
        for ax in axes:
            ax.axhline(q, color='#333333', linewidth=1, linestyle='-.')
            ax.set_xlabel(label)
            ax.set_ylabel('Full-model monitor loss (nats / target byte; lower is better)')
            ax.grid(True, alpha=.2)
            if key == 'application_bytes':
                ax.set_xscale('log')
            else:
                ax.set_xlim(left=0)
        axes[0].set_title('Complete learning curves')
        axes[0].set_ylim(1.7, 5.6)
        axes[1].set_title('Same observations, near-target loss range')
        axes[1].set_ylim(1.7, 2.25)
        methods = [Line2D([0], [0], color=color, label=arm, linewidth=2) for arm, color in COLORS.items()]
        seeds = [Line2D([0], [0], color='black', linestyle=style, label=f'Seed {seed}') for seed, style in STYLES.items()]
        markers = [Line2D([0], [0], color='black', marker='o', linestyle='none', label='Confirmed Q crossing'),
                   Line2D([0], [0], color='black', marker='x', linestyle='none', label='Q not reached by endpoint'),
                   Line2D([0], [0], color='#333333', linestyle='-.', label=f'Q = {q:.6f}')]
        fig.legend(handles=methods + seeds + markers, loc='lower center', ncol=6, fontsize=9)
        fig.suptitle('Exploratory matched-compute follow-up: new C versus retained DiLoCo')
        fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.25, wspace=.27)
        for suffix in ('svg', 'png'):
            metadata = {'Date': None} if suffix == 'svg' else {'Software': f'Matplotlib {matplotlib.__version__}'}
            fig.savefig(destination / f'loss_vs_{key}.{suffix}', dpi=150, metadata=metadata)
        plt.close(fig)
    (destination / 'README.md').write_text(
        '# Stored-observation figures\n\n'
        f'Rendered with Matplotlib {matplotlib.__version__} by `../plot_results.py`, after measured experiments. '
        'Original DiLoCo curves are retained; combined curves use the new compute-normalized schedule. All seeds were already seen; this is exploratory. Each line connects scheduled observations; '
        'the plot does not rerun training or interpolate endpoint quality. Combined endpoints use 99.06–99.90% of the common training FLOP cap; D8 uses 100.044%, D32 uses 100%. Combined runs consume more training data. The right panel changes only the loss-axis range. '
        'Communication uses a logarithmic x-axis and decimal GB. Bootstrap and physical network bytes are unmeasured. '
        'Dots mark the second consecutive qualifying evaluation; crosses mark runs without a confirmed crossing. '
        'A final loss below Q alone can therefore still have a cross. FLOPs are structural estimates including monitor evaluation. '
        'Times are sequential-worker laptop measurements, not distributed throughput.\n')


if __name__ == '__main__':
    render()
