#!/usr/bin/env python3
"""Archive the complete fresh cohort and reproduce every curvature record."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_ensemble as experiment
from benchmarks.copper_ensemble_analysis import analyze
from benchmarks.copper_ensemble_case import ANALYSIS_PROTOCOL, analyze_case
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.research_followup import digest, write_json
from matterweave import Cell

ROOT = experiment.ROOT
PRODUCER = '55a8dbf'


def complete_collection(folder):
    report = json.loads((folder/'collection.json').read_text())
    plan = experiment.cases(json.loads(experiment.PROTOCOL.read_text()))
    if (report['planned'] != 224 or report['completed'] != 224 or report['failed'] or
            sorted(row['name'] for row in report['cases']) != sorted(case['name'] for case in plan) or
            any(row['status'] != 'completed' for row in report['cases'])):
        raise ValueError('All 224 successful declared pairs are required; retain incomplete outcomes')
    sweeps = json.loads((folder/'curvature-collection.json').read_text())
    expected = sorted(c['name'] for c in plan if c.get('response') == 'fluctuation')
    if (sweeps['planned'] != 64 or sweeps['completed'] != 64 or sweeps['failed'] or
            sorted(r['name'] for r in sweeps['cases']) != expected or any(r['status'] != 'completed' for r in sweeps['cases'])):
        raise ValueError('All 64 uniquely owned curvature records are required')
    for record in sweeps['cases']:
        if digest(folder/record['artifact']) != record['sha256']:
            raise ValueError('Collected curvature record differs')
    return plan


def store_original(source, dest, relative, artifacts, storage):
    path = source/relative; target = dest/relative; target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.with_name(target.name+'.gz').exists():
        raise ValueError('Refuse to replace an archived observation: '+str(relative))
    if path.suffix in ('.data', '.txt'):
        target = target.with_name(target.name+'.gz')
        target.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
        storage[str(relative)] = str(target.relative_to(dest))
    else:
        shutil.copyfile(path, target)
    artifacts[str(relative)] = digest(path)


def publish(source, dest, gates, workers):
    complete_collection(source)
    oracle = json.loads((source/'oracle.json').read_text())
    if not oracle['passed'] or oracle['configurations'] != 64 or oracle['energy_evaluations'] != 960:
        raise ValueError('All systematic source controls are required before archiving')
    if dest.exists():
        raise ValueError('Use a new destination; archived outcomes are never replaced')
    env = json.loads((source/'environment.json').read_text())
    if digest(gates/'results.json') != env['gates_sha256']:
        raise ValueError('Implementation gates differ from production')
    from benchmarks.copper_ensemble_media import verify as verify_media
    verify_media(source)
    dest.mkdir(parents=True); artifacts = {}; storage = {}
    names = ('environment.json', 'collection.json', 'analysis.json', 'summary.json', 'oracle.json',
             'sweeps-environment.json', 'curvature-collection.json')
    for name in names:
        store_original(source, dest, Path(name), artifacts, storage)
    for subtree in ('raw', 'curvature-cases', 'oracle', 'media'):
        for path in sorted((source/subtree).rglob('*')):
            if path.is_file():
                store_original(source, dest, path.relative_to(source), artifacts, storage)
    gate_dest = dest/'implementation-gates'; gate_dest.mkdir()
    gate_artifacts = {}; gate_storage = {}
    for path in sorted(gates.rglob('*')):
        if path.is_file():
            store_original(gates, gate_dest, path.relative_to(gates), gate_artifacts, gate_storage)
    for name, path in (('protocol.json', experiment.PROTOCOL), ('analysis-protocol.json', ANALYSIS_PROTOCOL)):
        shutil.copyfile(path, dest/name); artifacts[name] = digest(path)
    write_json(dest/'evidence.json', dict(artifacts=artifacts, storage=storage,
        gate_artifacts=gate_artifacts, gate_storage=gate_storage, publisher_sha256=digest(__file__),
        origin='All 224 fresh matched pairs and 64 systematic source configurations, without selecting diagnostic successes. '
               'Original text bytes are losslessly compressed; every original digest is retained. '
               '32 independent new parents; no production prefixes or earlier parents are replayed.'))
    return verify(dest, workers)


def check_artifacts(folder, artifacts, storage):
    for relative, expected in artifacts.items():
        stored = storage.get(relative, relative); payload = (folder/stored).read_bytes()
        if stored != relative:
            payload = gzip.decompress(payload)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Archived original differs: '+relative)


def verify_curve(args):
    folder, case = args; folder = Path(folder)
    path = folder/'curvature-cases'/(case['name']+'.json.gz')
    if json.loads(gzip.decompress(path.read_bytes())) != analyze_case(folder, case, write=False):
        raise ValueError('Exact configuration-by-configuration reanalysis differs: '+case['name'])
    return case['name']


def verify_oracle(folder, plan, env):
    report = json.loads((folder/'oracle.json').read_text())
    expected = {c['name'] for c in plan if c.get('response') == 'fluctuation'}
    if (not report['passed'] or report['configurations'] != 64 or report['energy_evaluations'] != 960 or
            len(report['results']) != 64 or {r['case'] for r in report['results']} != expected or
            report['lammps_sha256'] != env['lammps_sha256'] or
            report['program_sha256'] != digest(ROOT/'benchmarks/copper_ensemble_oracle.py') or
            report['analysis_protocol_sha256'] != digest(ANALYSIS_PROTOCOL)):
        raise ValueError('Systematic source controls differ')
    check_artifacts(folder, report['artifacts'], {})
    p = env['settings']; ap = json.loads(ANALYSIS_PROTOCOL.read_text()); models = {}
    maximum_energy = maximum_virial = 0.
    for row in report['results']:
        name = row['case']; raw = folder/'raw'/name
        if (not row['passed'] or row['configuration_sha256'] != digest(raw/'configurations.npz') or
                row['source_case_sha256'] != digest(raw/'complete.json') or row['step'] != 32000):
            raise ValueError('Static source selection differs')
        if row['model'] not in models:
            spec = p['models'][row['model']]
            models[row['model']] = experiment.prior.load_model(lammps_potentials()/spec['file'], spec)
        with np.load(raw/'configurations.npz') as arrays:
            index = arrays['steps'].tolist().index(32000)
            frozen = FrozenShear(models[row['model']], arrays['positions'][index], Cell(tuple(arrays['lengths'])),
                                 max(ap['energy_increments']), max(ap['shell_halfwidths_A']))
        screen = gzip.decompress((folder/'oracle'/name/'screen.txt.gz').read_bytes()).decode('ascii')
        reading = False; source = []
        for line in screen.splitlines():
            fields = line.split()
            if fields[:2] == ['Step', 'PotEng']:
                reading = True
            elif fields[:2] == ['Loop', 'time']:
                reading = False
            elif reading and len(fields) == 3 and fields[0] == '0':
                source.append(dict(energy=float(fields[1]), derivative=-float(fields[2])*row['volume_A3']/p['settings']['units']['lammps_bar_per_eV_per_A3']))
        if len(source) != 15:
            raise ValueError('Source log must retain all fifteen observations')
        for index, (h, sign) in enumerate((h, sign) for h in ap['energy_increments'] for sign in (-1, 0, 1)):
            current = frozen.evaluate(h*sign)
            for key, current_key in (('energy', 'energy'), ('derivative', 'first')):
                # The saved source expression multiplies after division; retain its rounding.
                if not np.isclose(source[index][key], row['source'][index][key], rtol=0., atol=1e-10):
                    raise ValueError('Source observations differ from their console log')
                if current[current_key] != row['native'][index][key]:
                    raise ValueError('Static native observation does not reproduce exactly')
            maximum_energy = max(maximum_energy, abs(current['energy']-source[index]['energy']))
            maximum_virial = max(maximum_virial, abs(current['first']-source[index]['derivative']))
    if maximum_energy >= ap['static_oracle']['energy_gate_eV'] or maximum_virial >= ap['static_oracle']['potential_virial_gate_eV']:
        raise ValueError('Systematic source field bound failed')
    return dict(configurations=64, evaluations=960, maximum_energy_difference_eV=maximum_energy,
                maximum_potential_virial_difference_eV=maximum_virial, log_observations_verified=True,
                native_static_states_recomputed=960)


def verify(dest, workers):
    evidence = json.loads((dest/'evidence.json').read_text())
    if evidence['publisher_sha256'] != digest(__file__):
        raise ValueError('Publisher changed after archiving')
    check_artifacts(dest, evidence['artifacts'], evidence['storage'])
    check_artifacts(dest/'implementation-gates', evidence['gate_artifacts'], evidence['gate_storage'])
    plan = complete_collection(dest); env = json.loads((dest/'environment.json').read_text())
    gates = json.loads((dest/'implementation-gates/results.json').read_text())
    if (digest(dest/'implementation-gates/results.json') != env['gates_sha256'] or not gates['passed'] or
            len(gates['cases']) != 8 or any(not r['passed'] or not r['exact_restart'] for r in gates['cases'])):
        raise ValueError('All eight original implementation controls are required')
    for name, expected in {**env['dependencies'], **env['runtime_sha256']}.items():
        if digest(ROOT/name) != expected or subprocess.check_output(['git', 'show', PRODUCER+':'+name], cwd=ROOT) != (ROOT/name).read_bytes():
            raise ValueError('Pre-collection producer differs: '+name)
    matrices_path = ROOT/'benchmarks/results/copper-path-validation/validation.json'
    matrices = json.loads(matrices_path.read_text())
    if not matrices['passed'] or {'matterweave/'+k:v for k,v in matrices['runtime_sha256'].items()} != env['runtime_sha256']:
        raise ValueError('Runtime differs from the four earlier full test matrices')
    stamp = json.loads((dest/'sweeps-environment.json').read_text())
    for name, expected in stamp['helpers_sha256'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('Frozen derivative implementation differs: '+name)
    if stamp['production_environment_sha256'] != digest(dest/'environment.json') or stamp['analysis_protocol_sha256'] != digest(ANALYSIS_PROTOCOL):
        raise ValueError('Sweep provenance differs')
    unstrained = [c for c in plan if c.get('response') == 'fluctuation']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reproduced = list(pool.map(verify_curve, [(str(dest), c) for c in unstrained]))
    saved = json.loads((dest/'analysis.json').read_text())
    if saved != analyze(dest, write=False):
        raise ValueError('Exact complete-cohort statistical reanalysis differs')
    oracle = verify_oracle(dest, plan, env)
    from benchmarks.copper_ensemble_media import verify as verify_media
    movies = verify_media(dest)
    report = dict(passed=True, exact_reanalysis=True, matched_pairs=224, independent_new_parents=32,
        particles=864, recorded_time_ns_per_engine=35.84, scalar_rows_per_engine=717024,
        unstrained_branches_recomputed=len(reproduced), configurations_recomputed=64*81,
        primary_configurations=64*48, source_controls=oracle, implementation_gates=8, movies=movies,
        frozen_producer_commit=PRODUCER, maximum_initial_state_difference=saved['maximum_initial_state_difference'],
        runtime_sha256=env['runtime_sha256'], previous_full_runtime_validation_sha256=digest(matrices_path),
        reanalysis_environment=dict(python=sys.version, numpy=np.__version__,
            extended_sum_mantissa_bits=int(np.finfo(np.longdouble).nmant)),
        evidence_sha256=digest(dest/'evidence.json'), analysis_sha256=digest(dest/'analysis.json'),
        verifier_sha256=digest(__file__), cross_route_diagnostic_states=sum(c['cross_route_diagnostic_passed'] for c in saved['conditions']),
        note='Every original receipt and all 5184 configuration sweeps reproduce. Earlier full matrices are reused only for identical 310 runtime modules. '
             'Numerical diagnostic failures are retained scientific results, not archival failures or additional independent replicas.')
    write_json(dest/'verification.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path); parser.add_argument('--gates', type=Path)
    parser.add_argument('--dest', type=Path, default=ROOT/'benchmarks/results/copper-ensemble')
    parser.add_argument('--workers', type=int, default=8); parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if not args.verify and (not args.source or not args.gates):
        parser.error('--source and --gates are required for archiving')
    result = verify(args.dest.resolve(), args.workers) if args.verify else publish(args.source.resolve(), args.dest.resolve(), args.gates.resolve(), args.workers)
    print('Verified all', result['matched_pairs'], 'fresh matched pairs,', result['configurations_recomputed'], 'saved configurations and 960 source controls.')
