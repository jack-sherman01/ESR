"""Standalone Python 3.8/matplotlib 3.1 compatible plotting worker, post-seal only."""
import csv
import json
from pathlib import Path
import sys


def main(directory):
    out = Path(directory)
    summary = json.loads((out / 'summary.json').read_text())
    if summary.get('status') != 'RECORDED_FINITE_PANEL_REPORT' or not (out / 'reference-seal.json').is_file():
        raise ValueError('Plots require validated real reference results and sealed decisions')
    if not (out.parent / 'decisions-seal.json').is_file():
        raise ValueError('Missing gate decision seal')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (out / 'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    methods = ['task-only', 'fixed', 'uniform', 'ce']
    colors = ['#777777', '#e69f00', '#0072b2', '#009e73']
    budgets = [1, 2, 4]
    metrics = [('new_violation_recall', 'Finite-panel regression recall'),
               ('child_violation_recall', 'Child violation recall'),
               ('UFAR', 'Unsafe false acceptance (UFAR)'),
               ('beneficial_retention', 'Beneficial retention')]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (metric, title) in zip(axes.flat, metrics):
        for method, color in zip(methods, colors):
            values = []
            for budget in budgets:
                match = [r for r in rows if r['scope'] == 'ALL' and r['metric'] == metric
                         and r['method'] == method and int(r['budget']) == budget]
                row = match[0] if match else {}
                values.append(float(row['value']) if row.get('value') else float('nan'))
            ax.plot(budgets, values, marker='o', color=color, label=method)
        ax.set(title=title, xlabel='Paired gate queries / update', ylabel='Fraction', ylim=(-.03, 1.03), xticks=budgets)
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('Frozen stratified panel; 10 selector blocks share physical outcomes')
    fig.tight_layout(rect=(0, .025, 1, .95))
    fig.text(.5, .01, 'Missing denominator = missing point; no IID error bars. Numerators/denominators: metrics.csv', ha='center', fontsize=8)
    for extension in ['png', 'pdf']:
        fig.savefig(str(out / ('budget-metrics.' + extension)), dpi=180)
    plt.close(fig)
    costs = summary['method_costs']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fields = [('mean_queries_per_update', 'Mean paired queries / update'),
              ('mean_first_violation_query', 'First violation query (detected only)'),
              ('queried_episode_wall_seconds', 'Sum of queried episode wall seconds')]
    for ax, (field, title) in zip(axes, fields):
        for method, color in zip(methods, colors):
            group = sorted((r for r in costs if r['method'] == method), key=lambda r: r['budget'])
            ax.plot([r['budget'] for r in group],
                    [r[field] if r[field] is not None else float('nan') for r in group],
                    marker='o', color=color, label=method)
        ax.set(title=title, xlabel='Budget', xticks=budgets)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Logical query costs; shared physical cache and warm-up reported separately')
    fig.tight_layout(rect=(0, 0, 1, .92))
    for extension in ['png', 'pdf']:
        fig.savefig(str(out / ('discovery-cost.' + extension)), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1])
