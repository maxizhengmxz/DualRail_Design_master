"""Plot saved branch evidence. This renderer never runs a gate search."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAW = 'raw_cz_fidelity'


def visible_candidates(rows, transitions, extension):
    """Show winners and both tracked branches near a supported exchange."""
    keep = {(i, 0) for i, row in enumerate(rows) if row['candidates']}
    index = {row['fc_ghz']: i for i, row in enumerate(rows)}
    for event in transitions:
        if event['status'] == 'unresolved continuation':
            continue
        left, right = index[event['left_ghz']], index[event['right_ghz']]
        allowed = {event['incoming'], event['outgoing']}
        for i in range(max(0, left - extension), min(len(rows), right + extension + 1)):
            keep.update((i, j) for j, point in enumerate(rows[i]['candidates']) if point['branch'] in allowed)
    return keep


def render(record, output, extension=5):
    if record.get('schema') != 'static-cz-branch-analysis-v1':
        raise ValueError('Expected a branches.json record from branch_analysis.py')
    if extension < 0:
        raise ValueError('The extension length must be nonnegative')
    rows = record['rows']
    transitions = record['transitions']
    output.mkdir(parents=True, exist_ok=True)
    visible = visible_candidates(rows, transitions, extension)
    ids = sorted({point['branch'] for row in rows for point in row['candidates']})
    colors = {branch: plt.get_cmap('tab20')(i % 20) for i, branch in enumerate(ids)}
    markers = ('o', 's', 'D', '^', 'v', 'P')
    symbols = {branch: markers[(i // 20) % len(markers)] for i, branch in enumerate(ids)}
    fig, axes = plt.subplots(3, 2, figsize=(8.3, 10.1), layout='constrained')
    plots = [
        ('Raw infidelity (%)', lambda g: 100 * (1 - g[RAW])),
        ('Post-selected infidelity (%)', lambda g: 100 * (1 - g['postselected_cz_fidelity'])),
        ('Hold (ns)', lambda g: g['time_ns']),
        ('Bare B1 (GHz)', lambda g: g['b_bare_f01_ghz'][0]),
        ('Bare B2 (GHz)', lambda g: g['b_bare_f01_ghz'][1]),
    ]
    for ax, (label, y) in zip(axes.flat, plots):
        for i, row in enumerate(rows):
            for j, point in enumerate(row['candidates']):
                if (i, j) in visible:
                    branch = point['branch']
                    ax.scatter(row['fc_ghz'], y(point['gate']), s=13, linewidths=.8,
                               facecolors=colors[branch] if j == 0 else 'none',
                               edgecolors=colors[branch], marker=symbols[branch], zorder=3)
            for link in row['links_from_previous']:
                a, b = link['left'], link['right']
                if not link['accepted'] or (i - 1, a) not in visible or (i, b) not in visible:
                    continue
                path = [*link['evidence']['forward'][:-1], row['candidates'][b]['gate']]
                ax.plot([g['fc_ghz'] for g in path], [y(g) for g in path], linewidth=.7,
                        color=colors[row['candidates'][b]['branch']])
        for event in transitions:
            if event['status'] == 'unresolved continuation':
                ax.axvspan(event['left_ghz'], event['right_ghz'], color='.65', alpha=.14)
        ax.set(xlabel='Coupler ON (GHz)', ylabel=label)
        ax.tick_params(direction='in', top=True, right=True)
        ax.grid(alpha=.2)
    axes.flat[-1].set_axis_off()
    axes.flat[-1].text(0, .9,
        'Filled marks show the best audited gate.\n'
        'Open marks show tracked competitors.\n'
        'Lines require bidirectional evidence.\n'
        'Gray intervals mark unresolved leader changes.',
        va='top', wrap=True, fontsize=9)
    fig.suptitle(f"Static CZ branches · {record['stage']}")
    pdf = output / 'branches.pdf'
    fig.savefig(pdf)
    plt.close(fig)
    with (output / 'ranked-gates.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('coupler_on_ghz', 'rank', 'branch', 'b1_ghz', 'b2_ghz', 'hold_ns',
                         'raw_fidelity', 'postselected_fidelity', 'survival', 'phase_error_rad', 'provenance'))
        for row in rows:
            for rank, point in enumerate(row['candidates'], 1):
                gate = point['gate']
                writer.writerow((row['fc_ghz'], rank, point['branch'], *gate['b_bare_f01_ghz'], gate['time_ns'],
                                 gate[RAW], gate['postselected_cz_fidelity'], gate['logical_survival'],
                                 gate['phase_error_rad'], point['provenance']))
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extension-points', type=int, default=5)
    args = parser.parse_args()
    print(render(json.loads(args.input.read_text(encoding='utf-8-sig')), args.output, args.extension_points))


if __name__ == '__main__':
    main()
