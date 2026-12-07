#!/usr/bin/env python3
"""Recompute seed-level material responses and retain all declared diagnostics."""

import argparse
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.analyze_system_studies import interval
from benchmarks.materials_campaign import FAMILIES, PROTOCOL, jobs_for, name_of
from benchmarks.system_studies import ROOT, T95, digest, write_json

ANALYSIS = ROOT/'benchmarks/materials-analysis-protocol.json'
REFERENCES = ROOT/'benchmarks/materials-campaign-references.json'


def decision(value, margin):
    if value['low'] >= -margin and value['high'] <= margin:
        status = 'within_margin'
    elif value['low'] > margin or value['high'] < -margin:
        status = 'beyond_margin'
    else:
        status = 'inconclusive'
    return dict(status=status, margin=margin, excludes_zero=bool(value['low'] > 0 or value['high'] < 0))


def size_contrast(small, large):
    a, b = np.asarray(small), np.asarray(large)
    paired = interval(b-a)
    mean = float(b.mean()-a.mean())
    se = float(np.sqrt(a.var(ddof=1)/4+b.var(ddof=1)/4))
    registered = dict(mean=mean, standard_error=se, low=mean-T95*se, high=mean+T95*se)
    return dict(mean=mean, low=min(registered['low'], paired['low']),
        high=max(registered['high'], paired['high']), registered_interval=registered,
        paired_sensitivity_interval=paired, interval='envelope_of_registered_and_paired', parents_per_size=4)


def reference_contrast(values, mean, se, rounding):
    sample = interval(values)
    error = float(np.sqrt(sample['standard_error']**2+se**2))
    delta = sample['mean']-mean
    return dict(mean=delta, low=delta-T95*error-rounding, high=delta+T95*error+rounding,
                reference_mean=mean, reference_standard_error=se, reference_rounding_half_step=rounding)


def trace(folder):
    return np.genfromtxt(folder/'scalars.csv', delimiter=',', names=True)


def read_parent(folder, protocol):
    note = json.loads((folder/'summary.json').read_text())
    if note['protocol_sha256'] != digest(PROTOCOL):
        raise ValueError('Parent protocol changed')
    for filename in ('scalars.csv', 'rdf.csv', 'preparation.csv', 'configurations.npz', 'configurations.dump.gz', 'final-checkpoint.npz'):
        file = folder/filename
        if file.exists() and digest(file) != note['artifacts'][filename]:
            raise ValueError('Recorded data changed: '+str(file))
    rows = trace(folder); p = protocol[note['family']]
    primary = (rows['time'] >= p['warm']-1e-12) & (rows['time'] < p['end']-1e-12)
    late = rows['time'] >= (p['warm']+p['end'])/2-1e-12
    if int(primary.sum()) != note['sample_rows']:
        raise ValueError('Parent sampling count differs')
    for key in note['means']:
        actual = float(rows[key][primary].mean())
        shift = float(rows[key][primary & late].mean()-rows[key][primary & ~late].mean())
        np.testing.assert_allclose([actual, shift], [note['means'][key], note['late_minus_early'][key]],
                                   rtol=2e-12, atol=1e-12)
    np.testing.assert_allclose(rows['msd'][-1], note['end_msd'], rtol=1e-13, atol=1e-13)
    return note


def analyze(data, out, selected='all'):
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text()); refs = json.loads(REFERENCES.read_text())
    reports = {}
    for family in FAMILIES:
        if selected not in ('all', family):
            continue
        jobs = [j for j in jobs_for(data, None) if j[0] == family]
        parents = {tuple(j[1:5]):read_parent(data/name_of(*j[:5]), protocol) for j in jobs}
        p = protocol[family]
        states = sorted(set((side, target, variant) for side, target, seed, variant in parents))
        keys = tuple(next(iter(parents.values()))['means'])
        report = dict(family=family, protocol_sha256=digest(PROTOCOL), analysis_protocol_sha256=digest(ANALYSIS),
            analysis_program_sha256=digest(__file__), reference_sha256=digest(REFERENCES),
            thermal_trajectories=len(parents), independent_seed_groups_per_state=4,
            states=[], temperature_response=[], size_response=[], cutoff_response=[], decisions=[])
        for side, target, variant in states:
            group = [parents[(side, target, seed, variant)] for seed in protocol['seeds']]
            state = dict(side=side, target=target, variant=variant, particles=group[0]['particles'],
                observations={k:interval([s['means'][k] for s in group]) for k in keys},
                late_minus_early={k:interval([s['late_minus_early'][k] for s in group]) for k in keys if k != 'msd'},
                end_msd=interval([s['end_msd'] for s in group]),
                max_rigid_error=max(s['max_rigid_error'] for s in group))
            report['states'].append(state)
            if family == 'polymer' and side == p['sides'][-1]:
                value = state['late_minus_early']['rg2']
                report['decisions'].append(dict(comparison='window', side=side, target=target,
                    observable='rg2', contrast=value, **decision(value, protocol['analysis']['polymer_window_margin_sigma2'])))
        for side in p['sides']:
            a, b = p['temperatures']
            contrast = {key:interval([parents[(side, b, seed, 'base')]['means'][key]-
                parents[(side, a, seed, 'base')]['means'][key] for seed in protocol['seeds']]) for key in keys}
            result = dict(side=side, high_minus_low=contrast)
            if family in ('silicon', 'salt'):
                result['secant_volume_expansion_per_K'] = interval([
                    (parents[(side, b, seed, 'base')]['means']['volume']/
                     parents[(side, a, seed, 'base')]['means']['volume']-1)/(b-a)
                    for seed in protocol['seeds']])
            report['temperature_response'].append(result)
        for target in p['temperatures']:
            contrast = {key:size_contrast(
                [parents[(p['sides'][0], target, seed, 'base')]['means'][key] for seed in protocol['seeds']],
                [parents[(p['sides'][1], target, seed, 'base')]['means'][key] for seed in protocol['seeds']]) for key in keys}
            report['size_response'].append(dict(target=target, cutoff='base', large_minus_small=contrast))
            if family == 'polymer':
                report['decisions'].append(dict(comparison='size', target=target, observable='rg2',
                    contrast=contrast['rg2'], **decision(contrast['rg2'], protocol['analysis']['polymer_size_margin_sigma2'])))
            if family == 'water':
                for key, margin in (('hbonds', protocol['analysis']['water_hbond_margin']),
                                    ('coordination', protocol['analysis']['water_coordination_margin'])):
                    report['decisions'].append(dict(comparison='size-base-cutoff', target=target,
                        observable=key, contrast=contrast[key], **decision(contrast[key], margin)))
        if family == 'water':
            side = p['cutoff_controls']['side']
            for target in p['cutoff_controls']['temperatures']:
                values = {key:interval([parents[(side, target, seed, 'longcut')]['means'][key]-
                    parents[(side, target, seed, 'base')]['means'][key] for seed in protocol['seeds']]) for key in keys}
                report['cutoff_response'].append(dict(side=side, target=target, long_minus_short=values))
                for key, margin in (('hbonds', protocol['analysis']['water_hbond_margin']),
                                    ('coordination', protocol['analysis']['water_coordination_margin'])):
                    report['decisions'].append(dict(comparison='cutoff', target=target, observable=key,
                        contrast=values[key], **decision(values[key], margin)))
            target = p['larger_control']['temperatures'][0]; large = p['larger_control']['side']
            values = {key:size_contrast([parents[(side, target, seed, 'longcut')]['means'][key] for seed in protocol['seeds']],
                [parents[(large, target, seed, 'larger')]['means'][key] for seed in protocol['seeds']]) for key in keys}
            report['size_response'].append(dict(target=target, cutoff='long', large_minus_small=values))
            for key, margin in (('hbonds', protocol['analysis']['water_hbond_margin']),
                                ('coordination', protocol['analysis']['water_coordination_margin'])):
                report['decisions'].append(dict(comparison='size-long-cutoff', target=target, observable=key,
                    contrast=values[key], **decision(values[key], margin)))
        report['reference_comparisons'] = []
        if family == 'argon':
            for state in report['states']:
                point = next(r for r in refs['lj_reference']['points'] if abs(r['temperature_reduced']-state['target']/119.8) < 1e-10)
                for key, ref_key, ref_se, rounding, margin in (
                    ('pressure_reduced', 'pressure_reduced', 'pressure_se', .00005 if point['temperature_reduced'] == .75 else .0005, protocol['analysis']['argon_reference_pressure_margin_reduced']),
                    ('energy_reduced', 'energy_reduced', 'energy_se', .0005, protocol['analysis']['argon_reference_energy_margin_reduced'])):
                    value = reference_contrast([parents[(state['side'], state['target'], seed, 'base')]['means'][key]
                        for seed in protocol['seeds']], point[ref_key], point[ref_se], rounding)
                    result = dict(side=state['side'], target=state['target'], observable=key,
                                  contrast=value, **decision(value, margin))
                    report['reference_comparisons'].append(result)
                    report['decisions'].append(dict(comparison='NIST-reference', **result))
        elif family in ('silicon', 'salt'):
            for state in report['states']:
                if family == 'silicon' and state['target'] != refs['silicon_experiment']['temperature_K']:
                    continue
                key = 'lattice_A' if family == 'silicon' else 'density_g_cm3'
                reference_value = refs['silicon_experiment']['lattice_A'] if family == 'silicon' else (
                    refs['salt_experiment']['density_intercept_g_cm3']+
                    refs['salt_experiment']['density_slope_g_cm3_K']*state['target'])
                value = state['observations'][key]
                report['reference_comparisons'].append(dict(side=state['side'], target=state['target'],
                    observable=key, reference=reference_value,
                    difference={field:value[field]-reference_value for field in ('mean', 'low', 'high')},
                    relative_difference_percent={field:100*(value[field]/reference_value-1) for field in ('mean', 'low', 'high')},
                    uncertainty_scope='Simulation seed intervals. Published metrological/calibration uncertainty remains separate.'))
        write_json(out/(family+'.json'), report)
        reports[family] = report
    return reports


def selected_movie(note):
    p = json.loads(PROTOCOL.read_text()); family = note['family']
    return (note['side'] == p[family]['sides'][-1] and note['target'] == p[family]['temperatures'][-1]
            and note['seed'] == p['seeds'][0] and note['variant'] == ('longcut' if family == 'water' else 'base'))


def publish(data, controls, out):
    for family in FAMILIES:
        if not (controls/(family+'.json')).is_file():
            raise ValueError('Finish every family numerical control before publishing')
    if not (controls/'static.json').is_file():
        raise ValueError('Finish the analytic and static controls before publishing')
    salt = json.loads((controls/'salt.json').read_text())
    if not salt['passed'] and not (controls/'salt-refinement/results.json').is_file():
        raise ValueError('Retain the completed salt refinement report alongside its original failures')
    out.mkdir(parents=True, exist_ok=False)
    p = json.loads(PROTOCOL.read_text())
    for job in jobs_for(data, None):
        source = data/name_of(*job[:5]); note = read_parent(source, p)
        destination = out/source.name; destination.mkdir()
        files = ['summary.json', 'scalars.csv', 'rdf.csv']
        if note['variant'] == 'base' and note['seed'] == p['seeds'][0] and note['target'] == p[note['family']]['temperatures'][0]:
            files.append('final-checkpoint.npz')
        if (source/'preparation.csv').exists():
            files.append('preparation.csv')
        if selected_movie(note):
            files += ['configurations.dump.gz' if note['ensemble'] == 'NPT' else 'configurations.npz']
        for name in files:
            shutil.copyfile(source/name, destination/name)
    shutil.copyfile(PROTOCOL, out/'protocol.json')
    shutil.copyfile(ANALYSIS, out/'analysis-protocol.json')
    shutil.copyfile(REFERENCES, out/'reference.json')
    shutil.copyfile(ROOT/'benchmarks/materials-campaign-data.md', out/'README.md')
    shutil.copyfile(data/'environment.json', out/'environment.json')
    shutil.copytree(controls, out/'controls', ignore=shutil.ignore_patterns('dump'))


def figures(data, reports, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False})
    protocol = json.loads(PROTOCOL.read_text()); refs = json.loads(REFERENCES.read_text())
    colors = ('#237a95', '#d27730')
    for family, report in reports.items():
        p = protocol[family]; fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.5), layout='constrained')
        for axis in axes.flat:
            axis.grid(alpha=.16)
        def by_temperature(axis, key, label, water_cutoff=False):
            for index, side in enumerate(p['sides']):
                rows = [s for s in report['states'] if s['side'] == side and s['variant'] == 'base']
                if water_cutoff:
                    rows = [s for s in report['states'] if s['side'] == p['sides'][-1] and s['variant'] == ('base' if index == 0 else 'longcut')]
                values = [r['observations'][key] for r in rows]
                axis.errorbar([r['target'] for r in rows], [v['mean'] for v in values],
                    yerr=[v['high']-v['mean'] for v in values], fmt='o-' if index == 0 else 's--', capsize=3, color=colors[index],
                    label=('6 A' if index == 0 else '7.5 A') if water_cutoff else f'N={rows[0]["particles"]}')
            axis.set(xlabel='Target temperature (reduced)' if family == 'polymer' else 'Target temperature (K)', ylabel=label)
            axis.legend(frameon=False)
        if family == 'argon':
            by_temperature(axes[0, 0], 'pressure_reduced', 'Reduced pressure')
            by_temperature(axes[0, 1], 'energy_reduced', 'Potential energy / epsilon')
            for ax, key in ((axes[0, 0], 'pressure_reduced'), (axes[0, 1], 'energy_reduced')):
                ax.plot([119.8*r['temperature_reduced'] for r in refs['lj_reference']['points']],
                        [r[key] for r in refs['lj_reference']['points']], 'D', color='#555555', label='NIST, N=10000')
                ax.legend(frameon=False)
        elif family == 'silicon':
            by_temperature(axes[0, 0], 'lattice_A', 'Lattice constant (A)')
            e = refs['silicon_experiment']; axes[0, 0].plot(e['temperature_K'], e['lattice_A'], 'D', color='#555555', label='CODATA')
            axes[0, 0].legend(frameon=False)
            by_temperature(axes[0, 1], 'tetrahedral_order', 'Four-neighbor tetrahedral order')
        elif family == 'salt':
            by_temperature(axes[0, 0], 'density_g_cm3', 'Density (g/cm^3)')
            t = np.linspace(1080, 1300, 80); e = refs['salt_experiment']
            density = e['density_intercept_g_cm3']+e['density_slope_g_cm3_K']*t
            axes[0, 0].plot(t, density, color='#555555', ls='--', label='Janz correlation')
            axes[0, 0].fill_between(t, density*.99, density*1.01, color='gray', alpha=.1)
            axes[0, 0].legend(frameon=False)
            by_temperature(axes[0, 1], 'unlike_coordination', 'Opposite-charge neighbors within 3.8 A')
        elif family == 'water':
            by_temperature(axes[0, 0], 'hbonds', 'Directed hydrogen bonds / molecule', True)
            by_temperature(axes[0, 1], 'coordination', 'O neighbors within 3.5 A', True)
        else:
            by_temperature(axes[0, 0], 'rg2', 'Mean Rg^2 (sigma^2)')
            rows = [r for r in report['decisions'] if r['comparison'] == 'window']
            axes[0, 1].errorbar([r['target'] for r in rows], [r['contrast']['mean'] for r in rows],
                yerr=[[r['contrast']['mean']-r['contrast']['low'] for r in rows],
                      [r['contrast']['high']-r['contrast']['mean'] for r in rows]], fmt='o', capsize=3, color=colors[0])
            axes[0, 1].axhspan(-.05, .05, color='#80ad8f', alpha=.18)
            axes[0, 1].axhline(0, color='gray', lw=1)
            axes[0, 1].set(xlabel='Temperature (reduced)', ylabel='Late-minus-early Rg^2 (sigma^2)', title='Large-cell window check, margin +/-0.05')
        side = p['sides'][-1]
        for index, target in enumerate(p['temperatures']):
            variant = 'longcut' if family == 'water' else 'base'
            folders = [data/name_of(family, side, target, seed, variant) for seed in protocol['seeds']]
            rows = [trace(f) for f in folders]
            key = 'rg2' if family == 'polymer' else 'crystal_order' if family == 'salt' else 'lattice_A' if family == 'silicon' else 'msd'
            values = np.array([r[key] for r in rows]); mean = values.mean(axis=0); half = T95*values.std(axis=0, ddof=1)/2
            keep = rows[0]['time'] >= p['warm']-1e-12 if key == 'msd' else np.ones(len(mean), dtype=bool)
            # MSD has no origin until the primary window begins; earlier zeros
            # are file placeholders and must not look like measured immobility.
            axes[1, 0].plot(rows[0]['time'][keep], mean[keep], color=colors[index], label=f'T={target:g}')
            axes[1, 0].fill_between(rows[0]['time'][keep], (mean-half)[keep], (mean+half)[keep], color=colors[index], alpha=.12)
            curves = [np.loadtxt(f/'rdf.csv', delimiter=',', skiprows=1) for f in folders]
            col = 2 if family == 'salt' else 1
            g = np.array([v[:, col] for v in curves]); average = g.mean(axis=0); error = T95*g.std(axis=0, ddof=1)/2
            axes[1, 1].plot(curves[0][:, 0], average, color=colors[index], label=f'T={target:g}')
            axes[1, 1].fill_between(curves[0][:, 0], np.maximum(0, average-error), average+error, color=colors[index], alpha=.12)
        axes[1, 0].axvspan(0, p['warm'], color='gray', alpha=.1)
        axes[1, 0].set(xlabel='Time (tau)' if family == 'polymer' else 'Time (ps)',
            ylabel={'polymer':'Mean Rg^2 (sigma^2)', 'salt':'Number-density Bragg order',
                    'silicon':'Lattice constant (A)'}.get(family, 'Oxygen mean squared displacement (A^2)' if family == 'water' else 'Mean squared displacement (A^2)'))
        axes[1, 1].set(xlabel='Distance (sigma)' if family == 'polymer' else 'Distance (A)',
                       ylabel='g_NaCl(r)' if family == 'salt' else 'g_OO(r)' if family == 'water' else 'g(r)')
        axes[1, 0].legend(frameon=False); axes[1, 1].legend(frameon=False)
        fig.suptitle({'argon':'Argon-scaled force-shifted LJ fluid', 'silicon':'Silicon at zero pressure',
            'salt':'Molten NaCl at one bar', 'water':'Refined rigid water: cutoff sensitivity',
            'polymer':'Fresh short-chain melts: longer sampling'}[family]+'\nFour seed groups per state; pointwise 95% intervals', fontsize=14)
        for ext in ('png', 'pdf'):
            fig.savefig(out/(family+'.'+ext), dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--family', choices=('all',)+FAMILIES, default='all')
    args = parser.parse_args()
    if not args.publish and args.out.resolve() == args.data.resolve():
        parser.error('Choose a separate analysis output directory')
    data = args.data
    if args.publish:
        if args.family != 'all' or args.controls is None:
            parser.error('Publish requires every family and completed --controls')
        publish(data, args.controls, args.out); data = args.out
    reports = analyze(data, args.out, args.family)
    figures(data, reports, args.out)
    files = [f for f in sorted(data.rglob('*')) if f.is_file() and f.name != 'verification.json']
    if args.family != 'all':
        files = [f for f in files if f.relative_to(data).parts[0].startswith(args.family+'-s')
                 or f.name in ('protocol.json', 'environment.json')]
    artifacts = {str(f.relative_to(data)):digest(f) for f in files}
    numerical = None
    refined = None
    if (data/'controls').is_dir() and args.family == 'all':
        numerical = {family:json.loads((data/'controls'/(family+'.json')).read_text())['passed'] for family in FAMILIES}
        path = data/'controls/salt-refinement/results.json'
        if path.is_file():
            refined = json.loads(path.read_text())['passed']
    write_json(args.out/'verification.json', dict(passed=True, protocol_sha256=digest(PROTOCOL),
        analysis_protocol_sha256=digest(ANALYSIS), families=list(reports),
        thermal_trajectories=sum(r['thermal_trajectories'] for r in reports.values()),
        numerical_control_status=numerical,
        separate_salt_mesh_refinement_passed=refined,
        parent_statistics_recomputed_from_all_scalar_traces=True, artifacts=artifacts,
        scope='Analysis and data integrity, not a claim that every practical comparison passed or every physical model is accurate.'))


if __name__ == '__main__':
    main()
