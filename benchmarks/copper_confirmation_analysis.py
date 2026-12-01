#!/usr/bin/env python3
"""Complete-cohort copper inference with shared-parent covariance retained."""
import argparse
import csv
import gzip
import hashlib
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from benchmarks.copper_confirmation import roots, branches
from benchmarks.copper_temperature_analysis import measurements, interval_rows, stiffness
from benchmarks.fluid_free_energy import inefficiency
from benchmarks.research_followup import digest, write_json

CRITICAL = 2.364624252
ENGINES = ('native', 'lammps')
ELASTIC = ('C11', 'C12', 'C44', 'B')
ANALYSIS_HELPERS = ('benchmarks/copper_confirmation.py', 'benchmarks/copper_temperature_analysis.py',
                    'benchmarks/fluid_free_energy.py', 'benchmarks/research_followup.py')


def uncertainty(center, variance):
    se = sqrt(max(0., float(variance)))
    return dict(mean=float(center), standard_error=se, lower=float(center)-CRITICAL*se, upper=float(center)+CRITICAL*se)


def interval(values):
    a = np.asarray(list(values), dtype=float)
    if a.shape != (8,) or not np.isfinite(a).all():
        raise ValueError('all eight finite independent parent values are required')
    return dict(uncertainty(a.mean(), a.var(ddof=1)/8), replicas=a.tolist(), n=8, degrees=7)


def independent_difference(a, b):
    interval(a); interval(b)
    a, b = np.asarray(a), np.asarray(b)
    return uncertainty(b.mean()-a.mean(), (a.var(ddof=1)+b.var(ddof=1))/8)


def contrasts(a, b, c):
    """A and B share cold parents; C has independently seeded warm parents."""
    for values in (a, b, c):
        interval(values)
    a, b, c = map(np.asarray, (a, b, c))
    va, vb, vc = (float(x.var(ddof=1))/8 for x in (a, b, c))
    cab = float(np.cov(a, b, ddof=1)[0, 1])/8
    temperature = uncertainty(np.mean(b-a), va+vb-2*cab)
    volume = uncertainty(np.mean(c-b), vc+vb)
    total = uncertainty(np.mean(c-a), vc+va)
    covariance = cab-vb
    result = dict(temperature_GPa=temperature, volume_GPa=volume, total_GPa=total,
                  contrast_covariance_GPa2=covariance,
                  summed_variance_GPa2=temperature['standard_error']**2+volume['standard_error']**2+2*covariance,
                  total_variance_GPa2=vc+va, paired_cold_covariance_of_means_GPa2=cab)
    x, y, z = (float(t.mean()) for t in (a, b, c))
    result['volume_fraction'] = None
    if total['lower']*total['upper'] > 0:
        gradient = np.array([(z-y)/(z-x)**2, -1/(z-x), (y-x)/(z-x)**2])
        covariance_matrix = np.array([[va, cab, 0.], [cab, vb, 0.], [0., 0., vc]])
        result['volume_fraction'] = uncertainty((z-y)/(z-x), gradient@covariance_matrix@gradient)
    return result


def expansion(a, b, delta):
    interval(a); interval(b)
    a, b = map(np.asarray, (a, b))
    if min(a) <= 0 or min(b) <= 0 or delta <= 0:
        raise ValueError('expansion needs positive lengths and increasing temperature')
    x, y = float(a.mean()), float(b.mean())
    return dict(uncertainty(log(y/x)/delta, (a.var(ddof=1)/(8*x*x)+b.var(ddof=1)/(8*y*y))/delta**2),
                unit='K^-1', low_lattice_A=x, high_lattice_A=y, ratio=y/x)


def verify_case(folder, curated=False):
    receipt = json.loads((folder/'complete.json').read_text())
    for name, expected in receipt['sha256'].items():
        path = folder/name
        if path.exists():
            actual = digest(path)
        elif path.with_name(path.name+'.gz').exists():
            actual = hashlib.sha256(gzip.decompress(path.with_name(path.name+'.gz').read_bytes())).hexdigest()
        else:
            raise ValueError('missing original observation: '+str(path))
        if actual != expected:
            raise ValueError('original observation digest differs: '+str(path))
    return receipt


def describe(rows, case, p, ensemble):
    params = p[ensemble]; dt = p['dt_ps']; start, end = params['discard_ps'], params['duration_ps']
    expected = round(end/p['observation_ps'])+1
    stride = round(p['observation_ps']/dt)
    if len(rows) != expected or any(row['step'] != i*stride for i, row in enumerate(rows)):
        raise ValueError('observation count or cadence differs from protocol')
    if not all(np.isfinite(x) for row in rows for x in row.values()):
        raise ValueError('nonfinite observation')
    selected = interval_rows(rows, dt, start, end)
    def means(part):
        return {key: float(np.mean([r[key] for r in part])) for key in rows[0] if key != 'step'}
    halves = [means(part) for part in (selected[:len(selected)//2], selected[len(selected)//2:])]
    blocks = [dict(start_ps=float(t), means=means(interval_rows(rows, dt, float(t), float(t)+p['block_ps'])))
              for t in np.arange(start, end, p['block_ps'])]
    correlation = {}
    for key in ('lattice', 'internal_temperature', 'pressure', 'pxy'):
        values = [row[key] for row in selected]
        correlation[key] = dict(constant=True, g=None, effective_samples=None) if min(values) == max(values) else inefficiency(values)
    thermal_dof = 3*case['particles']-p['extra_dof']
    target_variance = 2*case['target']**2/thermal_dof
    variance = float(np.var([r['internal_temperature'] for r in selected], ddof=1))
    return dict(observations=len(selected), means=means(selected), halves=halves, blocks=blocks, correlation=correlation,
                internal_temperature_variance_K2=variance, canonical_temperature_variance_K2=target_variance,
                kinetic_variance_ratio=variance/target_variance,
                maximum_com_kinetic_fraction=max(r['com_kinetic_fraction'] for r in selected),
                maximum_absolute_momentum=max(abs(r[k]) for r in selected for k in ('com_px', 'com_py', 'com_pz')))


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False)+'\n').encode('ascii')


def analyze(data, write=True):
    environment = json.loads((data/'environment.json').read_text()); p = environment['settings']
    if environment['pilot']:
        raise ValueError('pilots are excluded from production inference')
    bases, strains = roots(p), branches(p)
    for phase, expected in (('npt', bases), ('nvt', strains)):
        collection = json.loads((data/(phase+'-collection.json')).read_text())
        if collection['failed'] or collection['planned'] != len(expected) or sorted(r['name'] for r in collection['cases']) != sorted(r['name'] for r in expected):
            raise ValueError('analysis requires every planned successful '+phase+' case')
        if any(r['status'] != 'completed' for r in collection['cases']):
            raise ValueError('failed production case retained')
    details, receipts = {}, {}
    for case in bases+strains:
        folder = data/'raw'/case['name']; receipt = verify_case(folder)
        if receipt['name'] != case['name']:
            raise ValueError('case receipt identifier differs')
        if 'mode' in case and receipt['parent_sha256'] != digest(data/'raw'/case['root_name']/'complete.json'):
            raise ValueError('strain parent receipt changed')
        receipts[case['name']] = digest(folder/'complete.json')
        ensemble = 'nvt' if 'mode' in case else 'npt'
        details[case['name']] = dict(case=case, ensemble=ensemble, metrics={engine: describe(measurements(folder/relative), case, p, ensemble)
            for engine, relative in (('native', 'energies.csv.gz'), ('lammps', 'lammps/energies.csv.gz'))})
    estimates = []
    for base in bases:
        configurations = [('own_npt_volume', p['nvt']['strain'], base['target'])]
        if base['side'] == p['secondary_strain']['supercell'] and base['replica'] == p['secondary_strain']['replica']:
            configurations.append(('own_npt_volume', p['secondary_strain']['strain'], base['target']))
        if base['side'] == p['fixed_volume']['supercell'] and base['target'] == p['fixed_volume']['reference_temperature_K']:
            configurations.append(('cold_npt_volume', p['nvt']['strain'], p['fixed_volume']['target_temperature_K']))
        for reference, h, target in configurations:
            selected = [r for r in strains if r['root_name'] == base['name'] and r['reference'] == reference and r['amplitude'] == h]
            if len(selected) != 6:
                raise ValueError('all six paired strain branches are required')
            record = dict(root_name=base['name'], replica=base['replica'], particles=base['particles'], target_K=target, reference=reference, amplitude=h, engines={})
            for engine in ENGINES:
                metrics = {(r['mode'], int(np.sign(r['amount']))): details[r['name']]['metrics'][engine] for r in selected}
                record['engines'][engine] = dict(full=stiffness({key: m['means'] for key, m in metrics.items()}, h),
                    halves=[stiffness({key: m['halves'][i] for key, m in metrics.items()}, h) for i in range(2)],
                    blocks=[stiffness({key: m['blocks'][i]['means'] for key, m in metrics.items()}, h) for i in range(len(next(iter(metrics.values()))['blocks']))])
            estimates.append(record)
    groups = []
    for n in (4*side**3 for side in p['supercells']):
        for target, reference in [(t, 'own_npt_volume') for t in p['temperatures_K']]+([(600, 'cold_npt_volume')] if n == 4*p['fixed_volume']['supercell']**3 else []):
            selected = [r for r in estimates if r['particles'] == n and r['target_K'] == target and r['reference'] == reference and r['amplitude'] == p['nvt']['strain']]
            group = dict(particles=n, target_K=target, reference=reference, engines={})
            for engine in ENGINES:
                group['engines'][engine] = {key: interval(r['engines'][engine]['full'][key] for r in selected) for key in ELASTIC}
            group['paired_engine_difference_GPa'] = {key: interval(r['engines']['native']['full'][key]-r['engines']['lammps']['full'][key] for r in selected) for key in ELASTIC}
            groups.append(group)
    expansions, partitions, softening, npt_groups = [], [], [], []
    low, high = p['temperatures_K']
    for side in p['supercells']:
        n = 4*side**3
        for engine in ENGINES:
            lengths = [[details[r['name']]['metrics'][engine]['means']['lattice'] for r in bases if r['side'] == side and r['target'] == t] for t in (low, high)]
            expansions.append(dict(particles=n, engine=engine, **expansion(*lengths, high-low)))
            def elastic(t, ref='own_npt_volume'):
                return next(g for g in groups if g['particles'] == n and g['target_K'] == t and g['reference'] == ref)['engines'][engine]
            a, c = elastic(low), elastic(high)
            softening.append(dict(particles=n, engine=engine, differences_GPa={k: independent_difference(a[k]['replicas'], c[k]['replicas']) for k in ELASTIC}))
            if side == p['fixed_volume']['supercell']:
                b = elastic(high, 'cold_npt_volume')
                partitions.append(dict(particles=n, engine=engine, components={k: contrasts(a[k]['replicas'], b[k]['replicas'], c[k]['replicas']) for k in ELASTIC}))
        for target in (low, high):
            selected = [r for r in bases if r['side'] == side and r['target'] == target]
            keys = ('lattice', 'temperature', 'internal_temperature', 'full_temperature', 'pressure', 'com_kinetic_fraction')
            npt_groups.append(dict(particles=n, target_K=target, engines={engine: {k: interval(details[r['name']]['metrics'][engine]['means'][k] for r in selected)
                for k in keys} for engine in ENGINES},
                paired_engine_difference={k: interval(details[r['name']]['metrics']['native']['means'][k]-details[r['name']]['metrics']['lammps']['means'][k] for r in selected) for k in keys}))
    case_index = {}
    for name, detail in details.items():
        payload = json_bytes(detail); relative = 'case-analysis/'+name+'.json.gz'
        case_index[name] = dict(path=relative, decompressed_sha256=hashlib.sha256(payload).hexdigest())
        if write:
            destination = data/relative; destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(gzip.compress(payload, mtime=0))
    report = dict(settings=p, groups=groups, npt_groups=npt_groups, expansion=expansions, softening=softening, volume_temperature=partitions,
                  replica_stiffness=estimates, cases=case_index, receipt_sha256=receipts, protocol_sha256=environment['protocol_sha256'], analysis_sha256=digest(__file__),
                  analysis_helper_sha256={name: digest(Path(__file__).resolve().parents[1]/name) for name in ANALYSIS_HELPERS},
                  interpretation='Eight independent parents; paired strain branches, covariance-aware fixed-volume contrasts. Approximate pointwise df=7 intervals with unverified coverage. No data-dependent exclusions.')
    records = []
    for case in bases+strains:
        ensemble = 'NVT' if 'mode' in case else 'NPT'; params = p[ensemble.lower()]
        means = details[case['name']]['metrics']['native']['means']
        condition = '-'.join(map(str, ('Cu-u3', case['particles'], case['target'], ensemble, case.get('reference', 'own_npt_volume'), case.get('mode', 'base'), case.get('amount', 0))))
        records.append(dict(case, family='copper-confirmation', model='Cu_u3.eam', dt=p['dt_ps'], ensemble=ensemble, condition_id=condition,
            status='completed', result_directory='raw/'+case['name'],
            primary_metric=dict(label='Lattice' if ensemble == 'NPT' else 'Pressure', value=means['lattice'] if ensemble == 'NPT' else means['pressure'], unit='angstrom' if ensemble == 'NPT' else 'GPa'),
            analysis_window=dict(discard_step=round(params['discard_ps']/p['dt_ps']), end_step=round(params['duration_ps']/p['dt_ps']), block_steps=round(p['block_ps']/p['dt_ps']))))
    if write:
        write_json(data/'analysis.json', report)
        write_json(data/'summary.json', dict(protocol_sha256=environment['protocol_sha256'], count=len(records), failed=0, cases=records,
            limitations='One classical potential, finite cells/strain/sampling. Strain branches share parents; fixed-volume warm branches share cold parents. Approximate pointwise intervals; see complete protocol.'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args(); report = analyze(args.data.resolve())
    print(json.dumps(dict(groups=len(report['groups']), cases=len(report['cases']))))
