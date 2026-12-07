#!/usr/bin/env python3
"""Reproduce retrospective salt-paper observations from immutable evidence."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t

from benchmarks.analyze_materials_followup import interval, read_parent
from benchmarks.materials_followup import SALT
from benchmarks.publish_materials_followup import verify_inputs
from benchmarks.system_studies import ROOT, digest, write_json

PROTOCOL = ROOT/'benchmarks/salt-submission-analysis.json'
DEFAULT_DATA = ROOT/'benchmarks/results/materials-followup'


def bonferroni(values, comparisons, alpha):
    result = interval(values)
    critical = float(t.ppf(1-alpha/(2*comparisons), len(values)-1))
    half = critical*result['standard_error']
    result.update(low=result['mean']-half, high=result['mean']+half,
                  critical=critical, comparisons=comparisons, family_alpha=alpha)
    return result


def bias(observed, reference):
    return {key: 100*(observed[key]/reference-1) for key in ('mean', 'low', 'high')}


def analyze(data, out):
    verify_inputs(data)
    protocol = json.loads(PROTOCOL.read_text())
    ref = json.loads((data/'reference.json').read_text())['salt_experiment']
    source = json.loads((data/'salt-source.json').read_text())
    native = json.loads((data/'salt.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    records, windows, halves, central, responses = [], [], [], [], []
    series = {}
    scalar_hashes = {}
    for side in protocol['sides']:
        for target in protocol['temperatures_K']:
            reference = ref['density_intercept_g_cm3']+ref['density_slope_g_cm3_K']*target
            for grid in protocol['grids']:
                shifts = []
                for seed in protocol['source_groups']:
                    folder = data/'source'/f'salt-source-s{side}-T{target}-r{seed}-{grid}'
                    note = read_parent(folder, digest(SALT), source=True)
                    rows = np.genfromtxt(folder/'scalars.csv', delimiter=',', names=True)
                    series[(side, target, grid, seed)] = rows
                    scalar_hashes[str((folder/'scalars.csv').relative_to(ROOT))] = digest(folder/'scalars.csv')
                    shifts.append(note['late_minus_early']['density_g_cm3'])
                halves.append(dict(side=side, target=target, grid=grid,
                                   late_minus_early=interval(shifts)))
                for start, end in protocol['windows_ps']:
                    values = {key: [] for key in ('density_g_cm3', 'temperature', 'pressure_bar')}
                    for seed in protocol['source_groups']:
                        rows = series[(side, target, grid, seed)]
                        selected = rows[(rows['time'] >= start-1e-10) & (rows['time'] < end-1e-10)]
                        if len(selected) != round((end-start)/.1):
                            raise ValueError('Incomplete secondary window')
                        means = {key: float(selected[key].mean()) for key in values}
                        records.append(dict(side=side, target=target, grid=grid, seed=seed,
                                            start_ps=start, end_ps=end, **means))
                        for key in values:
                            values[key].append(means[key])
                    density = interval(values['density_g_cm3'])
                    item = dict(side=side, particles=8*side**3, target=target, grid=grid,
                                start_ps=start, end_ps=end,
                                observations={key: interval(value) for key, value in values.items()},
                                reference_g_cm3=reference, relative_bias_percent=bias(density, reference))
                    windows.append(item)
                    if side == 4 and grid == 'doubled' and (start, end) == (10, 40):
                        p = protocol['central_density_intervals']
                        simultaneous = bonferroni(values['density_g_cm3'], p['comparisons'], p['family_alpha'])
                        central.append(dict(target=target, reference_g_cm3=reference,
                                            density=simultaneous,
                                            relative_bias_percent=bias(simultaneous, reference)))
    for side in protocol['sides']:
        for grid in protocol['grids']:
            differences, bias_changes = [], []
            for seed in protocol['source_groups']:
                means = []
                for target in protocol['temperatures_K']:
                    rows = series[(side, target, grid, seed)]
                    selected = rows[(rows['time'] >= 10-1e-10) & (rows['time'] < 40-1e-10)]
                    means.append(float(selected['density_g_cm3'].mean()))
                a, b = protocol['temperatures_K']
                ra = ref['density_intercept_g_cm3']+ref['density_slope_g_cm3_K']*a
                rb = ref['density_intercept_g_cm3']+ref['density_slope_g_cm3_K']*b
                differences.append((means[1]-means[0])/(b-a))
                bias_changes.append(100*(means[1]/rb-means[0]/ra))
            responses.append(dict(side=side, grid=grid, slope_g_cm3_K=interval(differences),
                                  relative_bias_change_percentage_points=interval(bias_changes)))
    fields = tuple(records[0])
    with (out/'seed-window-means.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(records)
    report = dict(schema='matterweave-salt-submission-results-v1',
                  protocol=protocol, protocol_sha256=digest(PROTOCOL),
                  analysis_sha256=digest(__file__), scipy=scipy.__version__, numpy=np.__version__,
                  source_trajectories=32, source_groups_per_state=4, new_trajectories=0,
                  windows=windows, source_half_window=halves, central=central,
                  thermal_response=responses, source=source, native=native,
                  original_decisions=json.loads((data/'decisions.json').read_text()),
                  scalar_sources=scalar_hashes,
                  evidence_verification_sha256=digest(data/'verification.json'))
    write_json(out/'results.json', report)
    figures(report, series, out)
    (out/'README.md').write_text((ROOT/'benchmarks/salt-submission-data.md').read_text())
    write_json(out/'verification.json', dict(
        passed=True, new_trajectories=0, source_groups_per_state=4,
        secondary_window_combinations=len(windows), seed_window_rows=len(records),
        analysis_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
        inputs={str(p.relative_to(ROOT)): digest(p) for p in
                (data/'verification.json', data/'salt-source.json', data/'salt.json', data/'decisions.json')},
        artifacts={p.name: digest(p) for p in sorted(out.iterdir()) if p.name != 'verification.json'},
        scope=protocol['scope']))
    return report


def figures(report, series, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    def save(fig, name):
        fig.savefig(out/(name+'.png'), dpi=180)
        fig.savefig(out/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    colors = {'original': '#237a95', 'doubled': '#d27730'}
    for i, side in enumerate((3, 4)):
        ax = axes[i]
        for grid in ('original', 'doubled'):
            rows = [r for r in report['source']['states'] if r['side'] == side and r['grid'] == grid]
            for row in rows:
                v = row['reference']['relative_difference_percent']
                x = row['target']+(-4 if grid == 'original' else 4)
                ax.errorbar(x, v['mean'], yerr=[[v['mean']-v['low']], [v['high']-v['mean']]],
                            fmt='o' if grid == 'original' else 's', capsize=4, color=colors[grid])
            ax.plot([], [], 'o' if grid == 'original' else 's', color=colors[grid], label=grid+' mesh')
        ax.axhspan(-1, 1, color='gray', alpha=.15, label='Historical calibration context')
        ax.axhline(0, color='gray', lw=1)
        ax.set(title=f'{8*side**3} ions', xlabel='Target temperature (K)',
               ylabel='Density minus Janz reference (%)', xticks=[1083, 1300])
        ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.15)
    fig.suptitle('Finite-window density underprediction at both mesh resolutions\nFour independent source groups; pointwise 95% intervals; x positions offset for clarity')
    save(fig, 'density')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    selected_windows = report['protocol']['windows_ps']
    for ax, target in zip(axes, (1083, 1300)):
        for i, side in enumerate((3, 4)):
            rows = [r for r in report['windows'] if r['side'] == side and r['target'] == target and r['grid'] == 'doubled']
            v = [r['relative_bias_percent'] for r in rows]
            ax.errorbar(np.arange(5)+(-.08 if i == 0 else .08), [r['mean'] for r in v],
                        yerr=[[r['mean']-r['low'] for r in v], [r['high']-r['mean'] for r in v]],
                        fmt='o' if i == 0 else 's', capsize=3, label=f'{8*side**3} ions')
        ax.axhspan(-1, 1, color='gray', alpha=.15)
        ax.set(title=f'{target} K, doubled mesh', xticks=range(5),
               xticklabels=[f'[{a},{b})' for a, b in selected_windows],
               xlabel='Secondary window (ps)', ylabel='Density minus reference (%)')
        ax.legend(frameon=False); ax.grid(alpha=.15)
    fig.suptitle('Retrospective window sensitivity, all selections retained\nPointwise 95% intervals; overlapping windows share data and are not independent')
    save(fig, 'windows')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    for ax, target in zip(axes, (1083, 1300)):
        for seed in report['protocol']['source_groups']:
            rows = series[(4, target, 'doubled', seed)]
            ax.plot(rows['time'], rows['density_g_cm3'], lw=.75, alpha=.7, label=str(seed))
        reference = next(r['reference_g_cm3'] for r in report['central'] if r['target'] == target)
        ax.axhspan(.99*reference, 1.01*reference, color='gray', alpha=.15)
        ax.axvspan(0, 10, color='#237a95', alpha=.08)
        ax.set(title=f'512 ions, {target} K, doubled mesh', xlabel='Time after hot preparation (ps)', ylabel='Density (g/cm^3)')
        ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.15)
    fig.suptitle('Individual source trajectories; shaded first 10 ps excluded\nReference band is historical calibration context, not a simulation confidence interval')
    save(fig, 'traces')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path, default=ROOT/'benchmarks/results/salt-submission')
    args = parser.parse_args()
    result = analyze(args.data.resolve(), args.out.resolve())
    print('Reanalyzed all 32 source branches;', len(result['windows']),
          'retrospective state/window combinations; no new trajectories.')


if __name__ == '__main__':
    main()
