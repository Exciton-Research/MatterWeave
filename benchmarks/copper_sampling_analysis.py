#!/usr/bin/env python3
"""Analyze every registered diagnostic branch with the frozen estimators."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks import copper_sampling as study
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.copper_mechanism import split_regular
from benchmarks.copper_confirmation_analysis import interval, independent_difference
from benchmarks.copper_ensemble_statistics import diagnostic_interval
from benchmarks.copper_stress_conventions import shear_responses
from benchmarks.research_followup import digest, write_json
from matterweave import Cell

ROOT = study.ROOT
PROTOCOL = ROOT/'benchmarks/protocols/copper-sampling-analysis-protocol.json'
HELPERS = ('benchmarks/copper_sampling_analysis.py', 'benchmarks/copper_mechanism.py',
    'benchmarks/copper_ensemble_curvature.py', 'benchmarks/copper_confirmation_analysis.py',
    'benchmarks/copper_ensemble_statistics.py', 'benchmarks/copper_stress_conventions.py')
WINDOWS = dict(primary=(320., 800.), early=(320., 560.), late=(560., 800.),
    prefix160=(320., 480.), prefix320=(320., 640.))


def read_rows(path):
    with gzip.open(path, 'rt', encoding='ascii', newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != study.FIELDS:
            raise ValueError('recorded scalar fields differ')
        return {key: np.asarray(values, dtype=float) for key, values in
            zip(study.FIELDS, zip(*([row[key] for key in study.FIELDS] for row in reader)))}


def selected(times, start, end):
    return (times >= start) & (times < end)


def curvature_window(rows, observations, start, end, cadence, p, target):
    """Canonical simple-shear response, with population potential-virial variance."""
    stride = round(cadence/p['scalar_ps'])
    if stride < 1 or abs(stride*p['scalar_ps']-cadence) > 1e-10:
        raise ValueError('cadence must be an integer multiple of the recorded grid')
    mask = selected(rows['elapsed_ps'], start, end)
    indices = np.flatnonzero(mask)[::stride]
    obs = [r for r in observations if start <= r['elapsed_ps'] < end]
    if not len(indices) or not obs:
        raise ValueError('empty analysis window')
    volume = rows['volume'][0]; conversion = p['units']['GPa_per_eV_per_A3']/volume
    fluctuation = -float(np.var(rows['wxy'][indices], ddof=0))*conversion/(target*p['units']['kb_eV_per_K'])
    pressure = float(np.mean(rows['pyy'][mask]))
    result = dict(window_ps=[start, end], cadence_ps=cadence, configurations=len(obs), virial_samples=len(indices),
        fluctuation_GPa=fluctuation, normal_pressure_GPa=pressure)
    for route, key in (('energy', 'energy_curvature_eV'), ('virial', 'virial_curvature_eV')):
        affine = float(np.mean([r[key]['0.0001'] for r in obs]))*conversion
        result[route] = dict(affine_GPa=affine, total_GPa=affine+fluctuation,
            green_GPa=affine+fluctuation+pressure)
    for name, key in (('regular', 'regular_eV'), ('nonlinear_density', 'nonlinear_density'),
            ('remaining_regular', 'remaining_regular')):
        result[name+'_GPa'] = float(np.mean([r[key] for r in obs]))*conversion
    boundary = float(np.mean([r['cutoff_shell_eV']['0.003'] for r in obs]))*conversion
    affine = result['regular_GPa']+boundary
    result['analytic'] = dict(boundary_GPa=boundary, affine_GPa=affine,
        total_GPa=affine+fluctuation, green_GPa=affine+fluctuation+pressure)
    return result


def analyze_case(data, case, out):
    p = json.loads(study.PROTOCOL.read_text()); ap = json.loads(PROTOCOL.read_text())
    folder = data/case['engine']/case['name']; receipt = study.verify_case(folder)
    if receipt['case'] != case or not receipt['passed'] or receipt['parent_checkpoint_sha256'] != digest(study.checkpoint(case, p)):
        raise ValueError('case or parent identity differs')
    rows = read_rows(folder/'energies.csv.gz'); count = round(p['duration_ps']/p['scalar_ps'])+1
    expected = np.arange(count)*p['scalar_ps']
    if (len(rows['step']) != count or any(not np.isfinite(v).all() for v in rows.values())
            or not np.allclose(rows['elapsed_ps'], expected, atol=1e-10, rtol=0)):
        raise ValueError('complete scalar grid required')
    offset = 80000 if case['engine'] == 'native' else 0
    if not np.array_equal(rows['step'], offset+np.arange(count)*round(p['scalar_ps']/case['dt_ps'])):
        raise ValueError('absolute and elapsed step grids differ')
    if not np.allclose(rows['volume'], rows['volume'][0], atol=1e-9, rtol=1e-13):
        raise ValueError('fixed cell volume changed')
    scalar = {}
    for name, (start, end) in WINDOWS.items():
        mask = selected(rows['elapsed_ps'], start, end)
        means = {key: float(np.mean(value[mask])) for key, value in rows.items() if key not in ('step', 'elapsed_ps')}
        dof = 3*case['particles']-3; kbt = p['units']['kb_eV_per_K']*p['states'][case['state']]['temperature_K']
        scalar[name] = dict(window_ps=[start, end], samples=int(mask.sum()), means=means,
            kinetic_variance_ratio=float(np.var(rows['kinetic'][mask], ddof=0))/(.5*dof*kbt*kbt))
    observations = []; windows = {}; energy_error = virial_error = closure = gauge_error = 0.
    if case['gamma'] == 0:
        with np.load(folder/'configurations.npz') as arrays:
            x = arrays['positions']; times = arrays['elapsed_ps']; steps = arrays['steps']; lengths = arrays['lengths']; types = arrays['types']
        grid = np.arange(81)*p['configuration_ps']
        if x.shape != (81, case['particles'], 3) or not np.isfinite(x).all() or not np.allclose(times, grid, atol=1e-10, rtol=0):
            raise ValueError('complete unstrained configuration grid required')
        if not np.array_equal(steps, offset+np.arange(81)*round(p['configuration_ps']/case['dt_ps'])) or not np.all(types == 1):
            raise ValueError('configuration step or copper identity differs')
        cell = Cell(tuple(lengths)); model = study.model(p)
        if not np.isclose(cell.volume, rows['volume'][0], rtol=1e-13):
            raise ValueError('configuration and scalar volumes differ')
        for positions, elapsed in zip(x, times):
            frozen = FrozenShear(model, positions, cell)
            value = frozen.sweep([1e-4], [.003]); split = split_regular(frozen)
            index = round(elapsed/p['scalar_ps'])
            energy_error = max(energy_error, abs(value['energy_eV']-rows['potential'][index]))
            virial_error = max(virial_error, abs(value['derivative_eV']+rows['wxy'][index]))
            closure = max(closure, abs(sum(split.values())-value['regular_eV']))
            for a in ap['validation']['gauge_transfers']:
                for s in ap['validation']['gauge_density_scales']:
                    transformed = split_regular(frozen, a, s)
                    gauge_error = max(gauge_error, *(abs(transformed[k]-split[k]) for k in split))
            observations.append(dict(elapsed_ps=float(elapsed), **value, **split))
        if energy_error > 1e-7 or virial_error > 1e-7 or closure > 1e-8 or gauge_error > 1e-8:
            raise ValueError('configuration energy, virial, split or gauge check failed')
        for name, (start, end) in WINDOWS.items():
            windows[name] = {str(c): curvature_window(rows, observations, start, end, c, p,
                p['states'][case['state']]['temperature_K']) for c in ap['virial_cadences_ps']}
            for c, entry in windows[name].items():
                if entry['configurations'] != round((end-start)/p['configuration_ps']) or entry['virial_samples'] != round((end-start)/float(c)):
                    raise ValueError('registered window count differs')
    record = dict(case=case, volume_A3=float(rows['volume'][0]), scalar=scalar, observations=observations, windows=windows,
        source_receipt_sha256=digest(folder/'complete.json'), analysis_protocol_sha256=digest(PROTOCOL),
        helper_sha256={name: digest(ROOT/name) for name in HELPERS},
        validation=dict(maximum_energy_error_eV=energy_error, maximum_virial_error_eV=virial_error,
            maximum_regular_closure_error_eV=closure, maximum_gauge_error_eV=gauge_error))
    path = out/'cases'/case['engine']/(case['name']+'.json.gz'); path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, indent=2, allow_nan=False)+'\n').encode('ascii')
    if path.exists() and gzip.decompress(path.read_bytes()) != payload:
        raise ValueError('refuse to replace different analysis')
    path.write_bytes(gzip.compress(payload, mtime=0)); return record


def group_key(case):
    return (case['engine'], case['state'], case['sampler'], case['dt_ps'], case['particles'])


def summarize(records):
    ap = json.loads(PROTOCOL.read_text()); groups = {}; strains = {}
    for row in records:
        case = row['case']; key = group_key(case)
        if case['gamma'] == 0:
            groups.setdefault(key, []).append(row)
        else:
            strains.setdefault((*key, abs(case['gamma'])), {}).setdefault(case['replica'], {})[int(np.sign(case['gamma']))] = row
    for rows in groups.values():
        rows.sort(key=lambda r: r['case']['replica'])
        if [r['case']['replica'] for r in rows] != list(range(8)):
            raise ValueError('eight unique parents required per condition')
    responses = {}
    for key, parents in strains.items():
        if sorted(parents) != list(range(8)) or any(set(v) != {-1, 1} for v in parents.values()):
            raise ValueError('both strain signs for eight parents required')
        responses[key] = {window: [shear_responses(parents[r][1]['scalar'][window]['means'],
            parents[r][-1]['scalar'][window]['means'], key[-1]) for r in range(8)] for window in WINDOWS}
    def values(key, window='primary', route='energy', cadence='0.05'):
        return np.array([r['windows'][window][cadence][route]['total_GPa'] for r in groups[key]])
    checks = []
    def check(label, difference, context):
        checks.append(dict(name=label, context=list(context), **diagnostic_interval(difference, ap['contrasts']['margin_GPa'])))
    summaries = []
    for key, rows in sorted(groups.items()):
        summaries.append(dict(condition=list(key), parents=8,
            estimators={route: interval(values(key, route=route)) for route in ('energy', 'virial', 'analytic')},
            scalar={quantity: interval(r['scalar']['primary']['means'][quantity] for r in rows)
                for quantity in ('temperature', 'pyy', 'kinetic')},
            kinetic_variance_ratio=interval(r['scalar']['primary']['kinetic_variance_ratio'] for r in rows)))
        for route in ('energy', 'virial', 'analytic'):
            check('late minus early: '+route, values(key, 'late', route)-values(key, 'early', route), key)
            for prefix in ('prefix160', 'prefix320'):
                check(prefix+' minus primary: '+route, values(key, prefix, route)-values(key, route=route), key)
            for c in ('0.2', '1.0', '2.0'):
                check('cadence '+c+' minus 0.05 ps: '+route,
                    values(key, route=route, cadence=c)-values(key, route=route), key)
        for route in ('virial', 'analytic'):
            check(route+' minus energy', values(key, route=route)-values(key), key)
        engine, state, sampler, dt, n = key
        if sampler == 'nose_hoover' and n == 864:
            other = (engine, state, 'langevin', dt, n)
            if other in groups:
                check('NH minus Langevin', values(key)-values(other), key)
        if dt == .001:
            other = (engine, state, sampler, .002, n)
            check('1 fs minus 2 fs', values(key)-values(other), key)
        if n == 2048:
            other = (engine, state, sampler, dt, 864)
            check('N2048 minus N864 curvature', values(key)-values(other), key)
        if engine == 'native':
            other = ('lammps', state, 'langevin', dt, n)
            check('native continuation minus fresh source branch', values(key)-values(other), key)
            old = json.loads((ROOT/'benchmarks/results/copper-ensemble/analysis.json').read_text())
            previous = next(r for r in old['conditions'] if r['condition']['model'] == 'mishin' and r['condition']['corner'] == state)
            check('new native minus original native window', values(key)-np.array(previous['estimators']['energy']['0.0001']['total']['replicas']), key)
    strain_summaries = []
    for key, windows in sorted(responses.items()):
        primary = windows['primary']
        strain_summaries.append(dict(condition=list(key), parents=8,
            estimates={quantity: interval(v[quantity] for v in primary) for quantity in ('cauchy', 'second_piola', 'normal_pressure')}))
        def strain_values(window='primary'):
            return np.array([v['cauchy'] for v in windows[window]])
        check('strain late minus early', strain_values('late')-strain_values('early'), key)
        for prefix in ('prefix160', 'prefix320'):
            check('strain '+prefix+' minus primary', strain_values(prefix)-strain_values(), key)
        for route in ('energy', 'virial', 'analytic'):
            check('source '+route+' curvature minus source strain', values(key[:-1], route=route)-strain_values(), key)
        if key[-1] == .0025:
            large = responses[(*key[:-1], .005)]['primary']
            check('h .0025 minus .005 strain', strain_values()-np.array([v['cauchy'] for v in large]), key)
        if key[4] == 2048:
            small = responses[(*key[:4], 864, key[-1])]['primary']
            check('N2048 minus N864 strain', strain_values()-np.array([v['cauchy'] for v in small]), key)
    thermal_changes = []
    for key in sorted(groups):
        if key[1] == 'A':
            warm = (key[0], 'C', *key[2:])
            if warm in groups:
                thermal_changes.append(dict(condition=list(key), contrast='C minus A',
                    estimates={route: independent_difference(values(key, route=route), values(warm, route=route))
                        for route in ('energy', 'virial', 'analytic')}))
    return dict(conditions=summaries, strain_conditions=strain_summaries, diagnostics=checks, thermal_changes=thermal_changes)


def verify_registration(data):
    environment = json.loads((data/'environment.json').read_text()); p = json.loads(study.PROTOCOL.read_text())
    ap = json.loads(PROTOCOL.read_text())
    registered = subprocess.check_output(['git', 'show', environment['source_commit']+':paper/copper-sampling-analysis-protocol.json'], cwd=ROOT)
    if registered != PROTOCOL.read_bytes() or ap['md_protocol_sha256'] != digest(study.PROTOCOL) or environment['protocol'] != p:
        raise ValueError('analysis protocol must match the precollection commit')
    if ap['derivative_helper_sha256'] != digest(ROOT/'benchmarks/copper_ensemble_curvature.py'):
        raise ValueError('frozen derivative helper differs')
    for name, expected in environment['helpers_sha256'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('production helper differs: '+name)
    if environment['runtime_sha256'] != {f.name: digest(f) for f in (ROOT/'matterweave').glob('*.py')}:
        raise ValueError('frozen dynamics runtime differs')
    for name, expected in environment['checkpoints'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('ancestral checkpoint differs')
    return environment, p


def analyze(data, out, workers=2):
    environment, p = verify_registration(data); out.mkdir(parents=True, exist_ok=True)
    plan = study.cases(p); collection = json.loads((data/'collection.json').read_text())
    if collection['planned'] != 152 or collection['completed'] != 152 or collection['failures']:
        raise ValueError('complete registered cohort required for inference')
    if sorted((r['case']['engine'], r['case']['name']) for r in collection['cases']) != sorted((c['engine'], c['name']) for c in plan):
        raise ValueError('collection identities differ')
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(analyze_case, data, c, out) for c in plan]
        for future in as_completed(futures):
            row = future.result(); records.append(row)
            print('Sampling analysis', len(records), '/152', row['case']['name'], flush=True)
    summary = summarize(records)
    report = dict(schema='matterweave-copper-sampling-v1', **summary,
        native_trajectories=16, source_trajectories=136, new_independent_parents=0,
        unstrained_trajectories=72, configurations_checked=sum(len(r['observations']) for r in records),
        helper_sha256={name: digest(ROOT/name) for name in HELPERS}, analysis_protocol_sha256=digest(PROTOCOL),
        environment_sha256=digest(data/'environment.json'), collection_sha256=digest(data/'collection.json'),
        case_sha256={str(path.relative_to(out)): digest(path) for path in sorted((out/'cases').rglob('*.gz'))},
        validation={key: max(r['validation'][key] for r in records) for key in records[0]['validation']},
        scope='Diagnostic selection after the original cohort, eight reused parent clusters per state. '
            'Native exact continuations and fresh source branches use different bath phases. '
            'All registered conditions, fixed windows, cadences and failed diagnostics retained. '
            'The larger-size check is restricted to Mishin C; no four-corner size extrapolation or new independent confirmation.')
    if report['configurations_checked'] != 5832 or len(report['conditions']) != 9 or len(report['strain_conditions']) != 5:
        raise ValueError('complete configuration or factorial count differs')
    write_json(out/'analysis.json', report); return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2); args = parser.parse_args()
    analyze(args.data.resolve(), args.out.resolve(), args.workers)
