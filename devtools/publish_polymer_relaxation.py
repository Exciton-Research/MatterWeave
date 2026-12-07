#!/usr/bin/env python3
"""Select the longer polymer evidence and plot its preparation dependence."""

import argparse
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.polymer_relaxation import PROTOCOL, analyze
from benchmarks.system_studies import T95, case_name, digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    p = json.loads(PROTOCOL.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    checks = []
    registration = json.loads((args.data/'registration.json').read_text())
    for side, target, seed in product(p['sides'], p['temperatures'], p['seeds']):
        name = case_name('polymer', side, target, seed)
        source = args.data/name; original = args.original/name
        note = json.loads((source/'summary.json').read_text())
        if note['source_sha256'] != registration['sources'][name]:
            raise ValueError('Continuation parent differs from the frozen registration')
        with np.load(source/'configurations.npz', allow_pickle=False) as new, np.load(original/'configurations.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(old['positions'][-1], new['positions'][0])
            if old['steps'][-1] != new['steps'][0]:
                raise ValueError('Continuation source integration step differs')
        a = np.genfromtxt(source/'scalars.csv', delimiter=',', names=True)[0]
        b = np.genfromtxt(original/'scalars.csv', delimiter=',', names=True)[-1]
        residual = max(abs(float(a[k])-float(b[k])) for k in a.dtype.names if k in b.dtype.names)
        if residual > 1e-10:
            raise ValueError('Continuation source thermodynamics differ')
        checks.append(dict(case=name, source_step=8000, positions_bitwise_equal=True,
                           max_source_scalar_residual=residual, source_checkpoint_sha256=note['source_sha256']))
        destination = args.out/name; destination.mkdir()
        for filename in ('summary.json', 'scalars.csv'):
            shutil.copyfile(source/filename, destination/filename)
        if side == p['sides'][-1] and seed == p['seeds'][0]:
            shutil.copyfile(source/'configurations.npz', destination/'configurations.npz')
    shutil.copyfile(PROTOCOL, args.out/'protocol.json')
    shutil.copyfile(args.data/'registration.json', args.out/'registration.json')
    report = analyze(args.out, args.out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.3), layout='constrained')
    colors = ('#237a95', '#d27730')
    for axis in axes.flat:
        axis.grid(alpha=.16)
    for col, side in enumerate(p['sides']):
        for index, target in enumerate(p['temperatures']):
            traces = []
            for seed in p['seeds']:
                name = case_name('polymer', side, target, seed)
                a = np.genfromtxt(args.original/name/'scalars.csv', delimiter=',', names=True)
                b = np.genfromtxt(args.data/name/'scalars.csv', delimiter=',', names=True)
                traces.append(np.concatenate((a['rg2'], b['rg2'][1:])))
            time = np.concatenate((a['time'], b['time'][1:]))
            mean = np.mean(traces, axis=0)
            axes[0, col].plot(time, mean, color=colors[index], label=f'T={target:g}')
        axes[0, col].axvspan(p['warm'], p['end'], color='#77a78e', alpha=.15)
        axes[0, col].axvline(40, color='gray', ls=':', lw=1)
        axes[0, col].set(xlabel='Elapsed time (tau)', ylabel='Mean Rg^2 (sigma^2)',
                         title=f'{side**3} beads; original + exact continuation')
        axes[0, col].legend(frameon=False)
    for index, side in enumerate(p['sides']):
        rows = [r for r in report['states'] if r['side'] == side]
        values = [r['observations']['rg2'] for r in rows]
        axes[1, 0].errorbar([r['target']+.008*(index-.5) for r in rows],
            [v['mean'] for v in values], yerr=[v['high']-v['mean'] for v in values],
            fmt='o-', capsize=3, color=colors[index], label=f'N={side**3}')
        shifts = [r['late_minus_early']['rg2'] for r in rows]
        axes[1, 1].errorbar([r['target']+.008*(index-.5) for r in rows],
            [v['mean'] for v in shifts], yerr=[v['high']-v['mean'] for v in shifts],
            fmt='o-', capsize=3, color=colors[index], label=f'N={side**3}')
    axes[1, 0].set(xlabel='Temperature (reduced)', ylabel='Mean Rg^2 (sigma^2)', title='Later primary window: 160-240 tau')
    axes[1, 1].axhline(0, color='gray', lw=1)
    axes[1, 1].set(xlabel='Temperature (reduced)', ylabel='Late-minus-early Rg^2 (sigma^2)', title='Window comparison: 200-240 minus 160-200 tau')
    axes[1, 0].legend(frameon=False); axes[1, 1].legend(frameon=False)
    fig.suptitle('Chain conformation after longer relaxation\nSame four parents per state; pointwise 95% intervals', fontsize=14)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out/('relaxation.'+ext), dpi=150)
    plt.close(fig)
    files = {str(f.relative_to(args.out)):digest(f) for f in sorted(args.out.rglob('*')) if f.is_file()}
    write_json(args.out/'verification.json', dict(passed=True, continued_parents=16,
        new_independent_parents=0, protocol_sha256=digest(PROTOCOL), continuity_checks=checks,
        parent_means_and_windows_recomputed=True, artifacts=files,
        scope='The original 10-40 tau observations are retained. Continuations share the original independent parents. Absence of a resolved late-window difference is not practical equivalence. Unselected coordinates and final checkpoints remain local.'))


if __name__ == '__main__':
    main()
