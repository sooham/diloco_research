"""Plot stored observations after all measured work; no training or new analysis."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COLORS = {'D8': '#0072b2', 'D32': '#009e73', 'C32': '#d55e00'}
STYLES = {4: '-', 5: '--', 6: ':'}
AXES = {'application_bytes': ('Measured application-protocol communication (GB, log scale)', 1e9),
        'training_target_exposures': ('Training target exposures (millions of bytes)', 1e6),
        'estimated_total_flops': ('Estimated training + completed monitor compute (TFLOPs)', 1e12),
        'elapsed_seconds': ('Elapsed laptop time through evaluation (minutes)', 60)}


def render():
    rows = [json.loads(p.read_text()) for p in sorted((HERE/'results').glob('*.json'))]
    analysis = json.loads((HERE/'analysis.json').read_text())
    costs = {row['id']: row for row in analysis['costs']}
    q = json.loads((HERE/'freeze.json').read_text())['Q']
    assert len(rows) == 9 and all(row.get('test_status') == 'complete' for row in rows)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.hashsalt': 'osp-diloco-phase5-target'})
    destination = HERE/'figures'; destination.mkdir(exist_ok=True)
    for key, (label, divisor) in AXES.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
        for run in rows:
            arm, seed = run['config']['arm'], run['config']['seed']
            points = run['evaluations']; reached = costs[run['id']]['to_Q']
            def x(point):
                return (point['communication']['application_bytes'] if key == 'application_bytes' else point[key])/divisor
            for ax in axes:
                ax.plot([x(e) for e in points], [e['loss'] for e in points], color=COLORS[arm],
                        linestyle=STYLES[seed], linewidth=1.5, alpha=.9)
                end = reached if reached else points[-1]
                ax.scatter([x(end)], [end['loss']], color=COLORS[arm], marker='o' if reached else 'x', s=35, zorder=4)
        for ax in axes:
            ax.axhline(q, color='#333333', linewidth=1, linestyle='-.')
            ax.set_xlabel(label); ax.set_ylabel('Full-model monitor loss (nats / target byte)')
            ax.grid(True, alpha=.2)
            if key == 'application_bytes': ax.set_xscale('log')
            else: ax.set_xlim(left=0)
        axes[0].set_title('All retained monitor observations'); axes[0].set_ylim(1.9, 5.75)
        axes[1].set_title('Same observations, near-target range'); axes[1].set_ylim(1.96, 2.25)
        handles = [Line2D([0], [0], color=c, label=a, linewidth=2) for a, c in COLORS.items()]
        handles += [Line2D([0], [0], color='black', linestyle=s, label=f'Seed {n}') for n, s in STYLES.items()]
        handles += [Line2D([0], [0], color='black', marker='o', linestyle='none', label='Confirmed Q; training stopped'),
                    Line2D([0], [0], color='black', marker='x', linestyle='none', label='Last observation before resource censor'),
                    Line2D([0], [0], color='#333333', linestyle='-.', label=f'Q = {q:.6f}')]
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9)
        fig.suptitle('Fresh-seed target-quality study: primary three-seed comparison incomplete')
        fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.26, wspace=.27)
        for suffix in ('svg', 'png'):
            metadata = {'Date': None} if suffix == 'svg' else {'Software': f'Matplotlib {matplotlib.__version__}'}
            fig.savefig(destination/f'loss_vs_{key}.{suffix}', dpi=150, metadata=metadata)
        plt.close(fig)
    (destination/'README.md').write_text(
        '# Stored-observation figures\n\n'
        f'Rendered with Matplotlib {matplotlib.__version__} after all measured work, using the original isolated plotting environment and lock. '
        'Lines join scheduled observations; no new observations or endpoint interpolation are generated. Dots are confirming target observations and selected stopping checkpoints. '
        'The cross for C32 seed 5 is its last complete observation/checkpoint at step352; resource censoring occurred later, during evaluation at step544. '
        'The missing partial evaluation and its unknown traffic/compute are not drawn, and this run has no target cost. Its cross lies outside the near-target panel. '
        'The primary three-seed screen remains incomplete. The right panel changes only the loss range. '
        'Communication uses decimal GB on a logarithmic axis and includes common evaluation snapshots through each observation, not the subsequent final checkpoint/STOP or test. '
        'Bootstrap and physical network traffic are unmeasured. Estimated FLOPs include completed monitor evaluations; data and elapsed-time axes expose other costs. '
        'Elapsed values are sequential-worker laptop observations, not distributed throughput.\n')


if __name__ == '__main__': render()
