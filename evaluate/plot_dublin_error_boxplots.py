"""Boxplots from evaluate_dublin.py endpoint archives; no mesh reload required."""
import argparse
import csv
import os
from pathlib import Path
import tempfile
import textwrap

import numpy as np

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'dublin_mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


METHOD_STYLES = {
    'ELSRPP_md_without_noisefilter': ('ELSRPP', '#963939', '^', 0),
    'Line3D++_md': ('Line3D++', '#f4a582', 'D', 1),
    'ELSRPP_ours_stage10_mode6': ('Ours', '#4b96df', 'o', 2),
    'ELSRPP_Ours_ridge_enhance_noisefilter': ('Ours (ridge enhance)', '#53a66a', 's', 3),
    'ELSRPP_Ours_stage10_debug': ('Ours (stage10 debug)', '#8d68b8', 'P', 4),
}


def error_values(distances):
    values = np.asarray(distances)
    if values.ndim == 2 and values.shape[1] == 2:
        return values.mean(axis=1)
    raise ValueError('Metric/input shape mismatch')


def plot_error_boxplots(samples, output, region_label='XY boundary inset 50 m',
                        show_median_values=True, city='Dublin', frame='fixed ELSRPP registration'):
    """samples contains (method name, N-by-2 endpoint distances) pairs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    values = [error_values(distances) for _, distances in samples]
    if not values or any(not len(data) or not np.isfinite(data).all() for data in values):
        raise ValueError('Boxplots require nonempty finite endpoint errors')
    labels = [f'{name}\nn = {len(data):,}' for (name, _), data in zip(samples, values)]
    for logarithmic in (False, True):
        fig, ax = plt.subplots(figsize=(max(8, 2.8 * len(samples)), 6))
        boxes = ax.boxplot(values, tick_labels=labels, patch_artist=True, widths=.5,
                           showfliers=logarithmic, whis=1.5,
                           medianprops={'color': '#111111', 'linewidth': 2},
                           flierprops={'marker': '.', 'markersize': 1.5, 'alpha': .15,
                                       'markeredgewidth': 0, 'markerfacecolor': '#777777'})
        for index, box in enumerate(boxes['boxes']):
            box.set_facecolor(plt.get_cmap('tab10')(index % 10))
            box.set_alpha(.65)
        for flier in boxes['fliers']:
            flier.set_rasterized(True)
        if logarithmic:
            ax.set_yscale('symlog' if any(np.any(data == 0) for data in values) else 'log',
                          **({'linthresh': .001} if any(np.any(data == 0) for data in values) else {}))
        else:
            ax.set_ylim(0, .6)
        for position, data in enumerate(values, 1):
            if not show_median_values:
                continue
            median = float(np.median(data))
            ax.annotate(f'{median:.5f} m', (position, median), xytext=(0, 10),
                        textcoords='offset points', ha='center', fontweight='bold')
        ax.set(title=f'{city}: {region_label} | {frame}',
               ylabel='Mean of two endpoint-to-mesh distances (m)')
        ax.grid(axis='y', alpha=.2)
        ax.tick_params(axis='x', labelsize=9)
        note = ('Full error range; logarithmic scale (symlog if exact zeros occur).'
                if logarithmic else 'Linear view 0–0.6 m; outlier markers hidden; all lines used in statistics.')
        fig.text(.5, .025, note + '\nBox: Q1–Q3; center: median; whiskers: 1.5 × IQR.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .12, 1, 1))
        prefix = 'endpoint'
        stem = prefix + ('_boxplots_log' if logarithmic else '_boxplots')
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'{stem}.{suffix}', dpi=190)
        plt.close(fig)


def distance_bin_totals(values_cm, weights, edges_cm):
    """[0,5], (5,10], ...; denominator includes weights beyond last edge."""
    values_cm, weights = np.asarray(values_cm), np.asarray(weights)
    if (values_cm.ndim != 1 or weights.shape != values_cm.shape or not len(weights)
            or not np.isfinite(values_cm).all() or not np.isfinite(weights).all()
            or np.any(values_cm < 0) or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError('Distances and weights must be finite nonnegative vectors with positive total weight')
    order = np.argsort(values_cm)
    positions = np.searchsorted(values_cm[order], edges_cm, side='right')
    accumulated = np.r_[0., np.cumsum(weights[order], dtype=np.float64)][positions]
    bins = np.diff(accumulated)
    bins[0] += accumulated[0]  # include exact zero distances
    return bins, accumulated[1:], float(weights.sum(dtype=np.float64)), positions


def plot_error_distribution(samples, output, region_label='XY inset 50 m', line_lengths=None):
    """Count or length bins and cumulative percentages over the entire evaluated set."""
    from matplotlib.ticker import PercentFormatter, ScalarFormatter
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style = METHOD_STYLES
    ordered = sorted(samples, key=lambda item: style.get(item[0], ('', '', '', 99))[3])
    edges = np.arange(0, 55, 5, dtype=float)  # centimeters
    x = np.arange(len(edges) - 1)
    width = .72 / len(ordered)
    records, bars, curves, labels = [], [], [], []
    weighted = line_lengths is not None
    totals = {}
    prefix = 'endpoint'
    stem = prefix + ('_distance_length_distribution' if weighted else '_distance_distribution')
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 12}):
        fig, ax = plt.subplots(figsize=(12, 6))
        cumulative_axis = ax.twinx()
        for index, (method, distances) in enumerate(ordered):
            values = error_values(distances) * 100
            if not len(values) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError('Distribution requires nonempty finite nonnegative distances')
            weights = np.asarray(line_lengths[method], dtype=float) if weighted else np.ones(len(values))
            bin_totals, accumulated, total, counts_le = distance_bin_totals(values, weights, edges)
            cumulative = accumulated / total * 100
            totals[method] = total
            label, color, marker, _ = style.get(method, (method, plt.get_cmap('tab10')(index), 'o', index))
            offset = (index - (len(ordered) - 1) / 2) * width
            bars.append(ax.bar(x + offset, bin_totals, width=width, color=color,
                               edgecolor='white', linewidth=.4, label=label))
            curves.append(cumulative_axis.plot(x, cumulative, color=color, marker=marker,
                                               markersize=7, linewidth=2, markeredgecolor='white',
                                               markeredgewidth=.6, label=label)[0])
            labels.append(label)
            for i, (bin_total, percent) in enumerate(zip(bin_totals, cumulative)):
                record = {'method': method, 'n_total': len(values),
                          'bin_low_cm': edges[i], 'bin_high_cm': edges[i + 1]}
                if weighted:
                    record.update({'total_length_m': total, 'length_m': float(bin_total),
                                   'cumulative_length_m': float(accumulated[i]),
                                   'cumulative_length_percent': float(percent),
                                   'length_above_50cm_m': float(weights[values > edges[-1]].sum())})
                else:
                    record.update({'count': int(bin_total), 'cumulative_count': int(counts_le[i + 1]),
                                   'cumulative_percent': float(percent),
                                   'n_above_50cm': int(len(values) - counts_le[-1])})
                records.append(record)
        ax.set_xticks(x, [f'{int(a)}–{int(b)}' for a, b in zip(edges[:-1], edges[1:])])
        ax.set_xlim(-.5, len(x) - .5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Distance (cm)', fontsize=19)
        ax.set_ylabel('Total line length (m)' if weighted else 'Count', fontsize=19)
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((3, 3))
        ax.yaxis.set_major_formatter(formatter)
        cumulative_axis.set_ylim(0, 100)
        cumulative_axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        cumulative_axis.set_ylabel('Cumulative length percent' if weighted else 'Cumulative percent', fontsize=19)
        ax.tick_params(direction='in')
        cumulative_axis.tick_params(direction='in')
        ax.legend(bars + curves, labels + labels, loc='center right',
                  bbox_to_anchor=(.98, .50), frameon=False, fontsize=11)
        if weighted:
            sample_note = '; '.join(f'{style.get(name, (name,))[0]}: L={totals[name]/1000:.2f} km'
                                    for name, _ in ordered)
        else:
            sample_note = '; '.join(f'{style.get(name, (name,))[0]}: n={len(d):,}' for name, d in ordered)
        metric_label = 'Mean of two endpoint distances'
        fig.text(.5, .02, metric_label + ' | ' + region_label
                 + '\n' + textwrap.fill(sample_note, width=135)
                 + '\nBins: [0,5], (5,10], …, (45,50] cm; denominator includes all evaluated '
                 + ('line length' if weighted else 'lines') + ', including errors >50 cm.',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .18 if len(sample_note)>135 else .15, 1, 1))
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'{stem}.{suffix}', dpi=220)
        plt.close(fig)
    with open(output / f'{stem}.csv', 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_threshold_curves(rows, output, region_label='XY boundary inset 50 m',
                          city='Dublin', frame='fixed registration'):
    """Plot saved whole-line surface metrics; no endpoint proxy or mesh query."""
    from matplotlib.ticker import PercentFormatter
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: METHOD_STYLES.get(row['label'], ('', '', '', 99))[3])
    specifications = [
        ('Mesh_Consistent_Length_m', 'mesh_consistent_length_vs_threshold',
         'Mesh-consistent length (km)', 1/1000, False),
        ('Mesh_Consistent_Length_Ratio_percent', 'mesh_consistent_length_ratio_vs_threshold',
         'Mesh-consistent length ratio', 1, True),
        ('Line_Precision_80_percent', 'line_precision80_vs_threshold',
         'Line Precision@80%', 1, True),
    ]
    suffix = '_Mesh_Consistent_Length_m'
    thresholds_by_method = {}
    records = []
    for row in ordered:
        thresholds = sorted(float(key[len('threshold_'):-len(suffix)].replace('_', '.'))
                            for key in row if key.startswith('threshold_') and key.endswith(suffix))
        if not thresholds:
            raise ValueError(f"Missing threshold metrics for {row['label']}")
        thresholds_by_method[row['label']] = thresholds
        for threshold in thresholds:
            prefix = 'threshold_' + str(threshold).replace('.', '_') + '_'
            values = [float(row[prefix + field]) for field, *_ in specifications]
            if not np.isfinite(values).all() or np.any(np.asarray(values) < 0):
                raise ValueError('Invalid threshold metrics')
            records.append({'method': row['label'], 'threshold_m': threshold,
                            'mesh_consistent_length_m': values[0],
                            'mesh_consistent_length_ratio_percent': values[1],
                            'line_precision80_percent': values[2]})
    if any(values != next(iter(thresholds_by_method.values())) for values in thresholds_by_method.values()):
        raise ValueError('Methods must use the same threshold list')
    for field, stem, ylabel, scale, percentage in specifications:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.axvspan(6, 20, color='#eeeeee', zorder=0)
        for index, row in enumerate(ordered):
            method = row['label']
            label, color, marker, _ = METHOD_STYLES.get(method, (method, plt.get_cmap('tab10')(index), 'o', index))
            thresholds = thresholds_by_method[method]
            y = [float(row['threshold_' + str(t).replace('.', '_') + '_' + field]) * scale
                 for t in thresholds]
            ax.plot(np.asarray(thresholds)*100, y, color=color, marker=marker,
                    linewidth=2, markersize=6, label=label)
        thresholds = next(iter(thresholds_by_method.values()))
        ax.set_xticks(np.asarray(thresholds)*100,
                      [f'{t*100:g}' for t in thresholds])
        ax.set_xlim(min(thresholds)*100-2, max(thresholds)*100+2)
        ax.set_ylim(bottom=0)
        if percentage:
            ax.set_ylim(0, 100)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set(xlabel='Distance threshold (cm)', ylabel=ylabel,
               title=f'{city}: {region_label}')
        ax.grid(alpha=.22)
        ax.legend(loc='lower right', frameon=True, fontsize=10)
        fig.text(.5, .025, f'Whole-line surface-distance metrics | {frame}. '
                 'Shaded range: 6–20 cm.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .06, 1, 1))
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'{stem}.{extension}', dpi=220)
        plt.close(fig)
    with open(output / 'threshold_metrics_curves.csv', 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+', type=Path, help='*_endpoint_errors.npz from evaluation')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'dublin')
    parser.add_argument('--region-label', default='XY boundary inset 50 m')
    args = parser.parse_args()
    samples, line_lengths, metrics = [], {}, []
    for path in args.archives:
        with np.load(path) as data:
            name = path.name.removesuffix('_endpoint_errors.npz')
            samples.append((name, data['endpoint_distances_m']))
            geometry = data['geometry_absolute']
            line_lengths[name] = np.linalg.norm(geometry[:, 1] - geometry[:, 0], axis=1)
    import json
    for path in args.archives:
        method = path.name.removesuffix('_endpoint_errors.npz')
        metrics.append(json.loads(path.with_name(method + '_metrics.json').read_text()))
    plot_error_boxplots(samples, args.output, region_label=args.region_label)
    plot_error_distribution(samples, args.output, region_label=args.region_label)
    plot_error_distribution(samples, args.output, region_label=args.region_label, line_lengths=line_lengths)
    plot_threshold_curves(metrics, args.output, region_label=args.region_label)


if __name__ == '__main__':
    main()
