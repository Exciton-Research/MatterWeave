#!/usr/bin/env python3
"""Recompute the system study from parent traces; publish selected evidence."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from benchmarks.system_studies import (PROTOCOL, ROOT, T95, case_name, digest,
                                      write_json)

FAMILIES = ('aluminium', 'polymer', 'water')
OBSERVATIONS = dict(aluminium=('temperature', 'potential_per_particle', 'pressure'),
    polymer=('temperature', 'pressure', 'bond_length', 'rg2', 'end_to_end2'),
    water=('temperature', 'potential_per_particle', 'pressure', 'coordination', 'hbonds'))


def interval(values):
    x = np.asarray(values, dtype=float)
    if len(x) != 4 or not np.isfinite(x).all():
        raise ValueError('Each interval requires four finite independent parent values')
    mean = float(x.mean()); se = float(x.std(ddof=1)/2)
    return dict(mean=mean, standard_error=se, low=mean-T95*se, high=mean+T95*se, parents=4)


def trace(folder):
    with (folder/'scalars.csv').open() as stream:
        return np.genfromtxt(stream, delimiter=',', names=True)


def read_parent(folder, protocol):
    summary = json.loads((folder/'summary.json').read_text())
    if summary['protocol_sha256'] != digest(PROTOCOL):
        raise ValueError('Parent protocol differs from the fixed protocol')
    for name in ('scalars.csv', 'rdf.csv'):
        if digest(folder/name) != summary['artifacts'][name]:
            raise ValueError('Published parent data changed: '+str(folder/name))
    rows = trace(folder)
    p = protocol[summary['family']]
    primary = (rows['time'] >= p['warm']-1e-12) & (rows['time'] < p['end']-1e-12)
    late = rows['time'] >= (p['warm']+p['end'])/2-1e-12
    for name in summary['means']:
        actual = float(np.mean(rows[name][primary]))
        shift = float(np.mean(rows[name][primary & late])-np.mean(rows[name][primary & ~late]))
        np.testing.assert_allclose([actual, shift], [summary['means'][name], summary['late_minus_early'][name]], rtol=2e-12, atol=1e-12)
    if int(primary.sum()) != summary['sample_rows']:
        raise ValueError('Parent sample count differs')
    return summary


def analyze(data, out):
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    results = {}
    for family in FAMILIES:
        p = protocol[family]
        parents = {}
        for side, temperature, seed in product(p['sides'], p['temperatures'], protocol['seeds']):
            name = case_name(family, side, temperature, seed)
            parents[(side, temperature, seed)] = read_parent(data/name, protocol)
        report = dict(family=family, protocol_sha256=digest(PROTOCOL), independent_parents=16,
                      states=[], temperature_response=[], size_response=[], half_dt=[])
        for side, temperature in product(p['sides'], p['temperatures']):
            group = [parents[(side, temperature, seed)] for seed in protocol['seeds']]
            observations = {k:interval([s['means'][k] for s in group]) for k in OBSERVATIONS[family]}
            shifts = {k:interval([s['late_minus_early'][k] for s in group]) for k in OBSERVATIONS[family]}
            observations['end_msd'] = interval([s['end_msd'] for s in group])
            report['states'].append(dict(side=side, target=temperature, particles=group[0]['particles'],
                observations=observations, late_minus_early=shifts,
                max_rigid_error=max(s['max_rigid_error'] for s in group)))
        for side in p['sides']:
            values = {}
            for key in OBSERVATIONS[family]:
                values[key] = interval([parents[(side, p['temperatures'][1], seed)]['means'][key]-
                    parents[(side, p['temperatures'][0], seed)]['means'][key] for seed in protocol['seeds']])
            report['temperature_response'].append(dict(side=side, high_minus_low=values))
        for temperature in p['temperatures']:
            values = {}
            for key in OBSERVATIONS[family]:
                small = np.array([parents[(p['sides'][0], temperature, seed)]['means'][key] for seed in protocol['seeds']])
                large = np.array([parents[(p['sides'][1], temperature, seed)]['means'][key] for seed in protocol['seeds']])
                mean = float(large.mean()-small.mean())
                se = float(np.sqrt(small.var(ddof=1)/4+large.var(ddof=1)/4))
                values[key] = dict(mean=mean, standard_error=se, low=mean-T95*se, high=mean+T95*se,
                                  parents_per_group=4, independent_groups=True)
            report['size_response'].append(dict(target=temperature, large_minus_small=values))
        for temperature in p['temperatures']:
            name = case_name(family, p['sides'][-1], temperature, protocol['seeds'][0], True)
            half = read_parent(data/name, protocol)
            full = parents[(p['sides'][-1], temperature, protocol['seeds'][0])]
            report['half_dt'].append(dict(target=temperature, parent=protocol['seeds'][0],
                half_minus_full={k:half['means'][k]-full['means'][k] for k in OBSERVATIONS[family]},
                inference='single paired seed, diagnostic only'))
        report['case_count'] = 18
        write_json(out/(family+'.json'), report)
        results[family] = report
    return results


def figures(data, controls, reports, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False, 'figure.dpi':150})
    protocol = json.loads(PROTOCOL.read_text()); colors = ('#237a95', '#d27730')
    for family in FAMILIES:
        p = protocol[family]; report = reports[family]
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), layout='constrained')
        for a in axes.flat:
            a.grid(alpha=.16)
        def by_temperature(axis, key, label, scale=1):
            for index, side in enumerate(p['sides']):
                rows = [s for s in report['states'] if s['side'] == side]
                values = [r['observations'][key] for r in rows]
                axis.errorbar([r['target']+(index-.5)*(p['temperatures'][1]-p['temperatures'][0])*.04 for r in rows],
                    [v['mean']*scale for v in values], yerr=[(v['high']-v['mean'])*scale for v in values],
                    fmt='o-', capsize=3, color=colors[index], label=f"N={rows[0]['particles']}")
            axis.set(xlabel='Temperature (reduced)' if family == 'polymer' else 'Temperature (K)', ylabel=label)
            axis.legend(frameon=False)
        if family == 'aluminium':
            eos = np.loadtxt(controls/'aluminium-eos.csv', delimiter=',', skiprows=1)
            axes[0, 0].plot(eos[:, 0], eos[:, 2], 'o-', color=colors[0])
            axes[0, 0].set(xlabel='Lattice constant (A)', ylabel='Potential energy (eV/atom)', title='Zero-temperature equation of state')
            by_temperature(axes[0, 1], 'pressure', 'Fixed-volume pressure (GPa)', 160.2176634)
            by_temperature(axes[1, 0], 'potential_per_particle', 'Potential energy (eV/atom)')
        elif family == 'polymer':
            by_temperature(axes[0, 0], 'rg2', 'Mean squared radius of gyration (sigma^2)')
            by_temperature(axes[0, 1], 'bond_length', 'Mean bond length (sigma)')
            for index, temperature in enumerate(p['temperatures']):
                rows = [trace(data/case_name(family, p['sides'][-1], temperature, seed)) for seed in protocol['seeds']]
                mean = np.mean([r['rg2'] for r in rows], axis=0)
                axes[1, 0].plot(rows[0]['time'], mean, color=colors[index], label=f'T={temperature:g}')
            axes[1, 0].axvspan(0, p['warm'], color='gray', alpha=.12)
            axes[1, 0].set(xlabel='Time (tau)', ylabel='Mean squared radius of gyration (sigma^2)', title='Large-cell chain relaxation; four-seed mean')
            axes[1, 0].legend(frameon=False)
        else:
            by_temperature(axes[0, 0], 'hbonds', 'Directed hydrogen bonds / molecule')
            by_temperature(axes[0, 1], 'coordination', 'O neighbors within 3.5 A')
            for index, temperature in enumerate(p['temperatures']):
                rows = [trace(data/case_name(family, p['sides'][-1], temperature, seed)) for seed in protocol['seeds']]
                mask = rows[0]['time'] >= p['warm']
                x = np.array([r['msd'][mask] for r in rows])
                mean = x.mean(axis=0); half = T95*x.std(axis=0, ddof=1)/2
                time = rows[0]['time'][mask]-p['warm']
                axes[1, 0].plot(time, mean, color=colors[index], label=f'{temperature:g} K')
                axes[1, 0].fill_between(time, mean-half, mean+half, color=colors[index], alpha=.13)
            axes[1, 0].set(xlabel='Time from sampling start (ps)', ylabel='Oxygen displacement (A^2)', title='Same-origin motion; no diffusion fit')
            axes[1, 0].legend(frameon=False)
        for index, temperature in enumerate(p['temperatures']):
            curves = [np.loadtxt(data/case_name(family, p['sides'][-1], temperature, seed)/'rdf.csv', delimiter=',', skiprows=1) for seed in protocol['seeds']]
            x = np.array([c[:, 1] for c in curves]); mean = x.mean(axis=0); half = T95*x.std(axis=0, ddof=1)/2
            axes[1, 1].plot(curves[0][:, 0], mean, color=colors[index], label=f'T={temperature:g}')
            axes[1, 1].fill_between(curves[0][:, 0], np.maximum(0, mean-half), mean+half, color=colors[index], alpha=.13)
        axes[1, 1].set(xlabel='Distance (sigma)' if family == 'polymer' else 'Distance (A)',
                       ylabel='g_OO(r)' if family == 'water' else 'g(r)', title='Large-cell radial distribution')
        axes[1, 1].legend(frameon=False)
        title = dict(aluminium='FCC aluminium: thermal pressure in a fixed cell',
            polymer='Short-chain melts: local bonds and collective conformation',
            water='Rigid water: temperature-dependent local structure')[family]
        fig.suptitle(title+'\nFour independent seeds per state; pointwise 95% intervals', fontsize=14)
        for ext in ('png', 'pdf'):
            fig.savefig(out/(family+'.'+ext))
        plt.close(fig)


def publish(production, controls, out):
    out.mkdir(parents=True, exist_ok=False)
    p = json.loads(PROTOCOL.read_text())
    for folder in sorted(production.iterdir()):
        if not (folder/'summary.json').exists():
            continue
        note = read_parent(folder, p)
        destination = out/folder.name; destination.mkdir()
        for filename in ('summary.json', 'scalars.csv', 'rdf.csv'):
            shutil.copyfile(folder/filename, destination/filename)
        if note['side'] == p[note['family']]['sides'][-1] and note['seed'] == p['seeds'][0] and not note['half_dt']:
            shutil.copyfile(folder/'configurations.npz', destination/'configurations.npz')
    shutil.copytree(controls, out/'controls', ignore=shutil.ignore_patterns('dump', '*-nve-*.csv'))
    for source in controls.glob('*-nve-*.csv'):
        shutil.copyfile(source, out/'controls'/source.name)
    shutil.copyfile(PROTOCOL, out/'protocol.json')
    modules = {str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))}
    env = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        producer_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        core_module_sha256=modules, protocol_sha256=digest(PROTOCOL),
        programs={str(f.relative_to(ROOT)):digest(f) for f in [ROOT/'benchmarks/system_studies.py',
            ROOT/'benchmarks/system_study_controls.py', Path(__file__)]},
        archive_scope='All 54 parent/control scalar traces, RDFs and summaries; six selected coordinate arrays; source inputs/stdout and twelve NVE traces. All final checkpoints and other coordinate arrays are retained locally and are reproducible, not distributed in this selection.')
    write_json(out/'environment.json', env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.publish and args.out.resolve() == args.data.resolve():
        parser.error('Choose a separate output directory to preserve the recorded data')
    controls = args.controls or args.data/'controls'
    if args.publish:
        publish(args.data, controls, args.out)
        data = args.out; controls = args.out/'controls'
    else:
        data = args.data
    reports = analyze(data, args.out)
    figures(data, controls, reports, args.out)
    numerical = json.loads((controls/'results.json').read_text())
    files = {str(f.relative_to(data)):digest(f) for f in sorted(data.rglob('*')) if f.is_file() and f.name not in ('verification.json',)}
    write_json(args.out/'verification.json', dict(schema='matterweave-system-study-analysis-v1',
        passed=True, protocol_sha256=digest(PROTOCOL), independent_parents=48,
        half_timestep_trajectories=6, nve_trajectories=12,
        parent_means_and_windows_recomputed_from_all_traces=True,
        numerical_controls_passed=numerical['passed'],
        scientific_scope='Exploratory finite-cell observations, pointwise intervals; no general equilibration or model-transferability claim',
        artifacts=files))


if __name__ == '__main__':
    main()
