#!/usr/bin/env python3
"""Exploratory, gauge-invariant split of the archived regular EAM curvature.

The force field, interpolation and trajectories remain unchanged. Gauge tests
transform derivatives algebraically, without interpolating a new potential.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_ensemble as cohort
from benchmarks.copper_ensemble_curvature import FrozenShear, table_second
from benchmarks.copper_ensemble_statistics import component_paths
from benchmarks.research_followup import digest, write_json
from matterweave import Cell

ROOT = cohort.ROOT
PROTOCOL = ROOT/'benchmarks/protocols/copper-sampling-analysis-protocol.json'
LABELS = ('nonlinear_density', 'remaining_regular', 'cutoff_boundary', 'fluctuation')


def split_regular(frozen, transfer=0., density_scale=1.):
    """Return D and R after the stated single-element EAM gauge transform."""
    if not np.isfinite(transfer) or not np.isfinite(density_scale) or density_scale <= 0:
        raise ValueError('finite transfer and positive density scale required')
    radius = np.linalg.norm(frozen.delta, axis=1)
    keep = radius < frozen.model.cutoff
    r = radius[keep]; d = frozen.delta[keep]
    if np.any(r == 0):
        raise ValueError('overlapping particles')
    labels = np.concatenate((frozen.i[keep], frozen.j[keep]))
    def accumulate(values):
        return np.bincount(labels, weights=np.tile(values, 2), minlength=len(frozen.x))
    f, fp = frozen.density.at(r); fpp = table_second(frozen.density, r)
    rho = accumulate(f)
    _, ep = frozen.embedding.at(rho); epp = table_second(frozen.embedding, rho)
    v, vp = frozen.pair.at(r)
    phi = v/r; phip = (vp-phi)/r
    phipp = (table_second(frozen.pair, r)-2*phip)/r
    rp = d[:, 0]*d[:, 1]/r
    rpp = d[:, 1]**2/r-(d[:, 0]*d[:, 1])**2/r**3
    # F_new(t)=F(t/s)+a*t/s, f_new=s*f, phi_new=phi-2*a*f.
    ep = (ep+transfer)/density_scale; epp = epp/density_scale**2
    phip = phip-2*transfer*fp; phipp = phipp-2*transfer*fpp
    rho_p = accumulate(density_scale*fp*rp)
    rho_pp = accumulate(density_scale*(fpp*rp**2+fp*rpp))
    nonlinear = float(np.sum(epp*rho_p**2, dtype=np.longdouble))
    remaining = float(np.sum(ep*rho_pp, dtype=np.longdouble)
        +np.sum(phipp*rp**2+phip*rpp, dtype=np.longdouble))
    return dict(nonlinear_density=nonlinear, remaining_regular=remaining)


def analyze_case(data, case, out):
    p = json.loads(cohort.PROTOCOL.read_text()); ap = json.loads(PROTOCOL.read_text())
    folder = data/'raw'/case['name']
    original = data/'curvature-cases'/(case['name']+'.json.gz')
    old = json.loads(gzip.decompress(original.read_bytes()))
    if old['case'] != case or old['source_case_receipt_sha256'] != digest(folder/'complete.json'):
        raise ValueError('original parent identity differs')
    spec = p['models'][case['model']]; potential = lammps_potentials()/spec['file']
    if digest(potential) != spec['sha256']:
        raise ValueError('potential differs')
    model = cohort.prior.load_model(potential, spec)
    with np.load(folder/'configurations.npz') as arrays:
        x = arrays['positions']; steps = arrays['steps']; lengths = arrays['lengths']
    cell = Cell(tuple(lengths)); old_values = {r['step']: r for r in old['observations']}
    rows = []; closure = gauge_error = 0.
    for positions, step in zip(x, steps):
        if not 64 <= int(step)*p['settings']['dt_ps'] < 160:
            continue
        frozen = FrozenShear(model, positions, cell)
        split = split_regular(frozen)
        closure = max(closure, abs(sum(split.values())-old_values[int(step)]['regular_eV']))
        for a in ap['validation']['gauge_transfers']:
            for s in ap['validation']['gauge_density_scales']:
                changed = split_regular(frozen, a, s)
                gauge_error = max(gauge_error, *(abs(changed[k]-split[k]) for k in split))
        rows.append(dict(step=int(step), **split))
    if len(rows) != 48 or closure > 1e-8 or gauge_error > 1e-8:
        raise ValueError('regular split or gauge validation failed')
    conversion = p['settings']['units']['GPa_per_eV_per_A3']/cell.volume
    components = {key: float(np.mean([r[key] for r in rows]))*conversion for key in LABELS[:2]}
    components.update(cutoff_boundary=old['windows']['full']['shell']['0.003']['boundary_GPa'],
        fluctuation=old['windows']['full']['fluctuation_GPa'])
    result = dict(case=case, observations=rows, components_GPa=components,
        maximum_closure_error_eV=closure, maximum_gauge_error_eV=gauge_error,
        inputs={os.path.relpath(path, ROOT): digest(path) for path in
            (folder/'configurations.npz', folder/'complete.json', original, potential)},
        analysis_protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__))
    path = out/'cases'/(case['name']+'.json.gz'); path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(result, indent=2, allow_nan=False)+'\n').encode('ascii')
    if path.exists() and gzip.decompress(path.read_bytes()) != payload:
        raise ValueError('refuse to replace different mechanism analysis')
    path.write_bytes(gzip.compress(payload, mtime=0))
    return result


def analyze(data, out, workers=2):
    p = json.loads(cohort.PROTOCOL.read_text()); out.mkdir(parents=True, exist_ok=True)
    plan = [c for c in cohort.cases(p) if c.get('response') == 'fluctuation']
    if len(plan) != 64:
        raise ValueError('all 64 original unstrained parents required')
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(analyze_case, data, c, out) for c in plan]
        for future in as_completed(futures):
            record = future.result(); records.append(record)
            print('Mechanism', len(records), '/64', record['case']['name'], flush=True)
    paths = []
    for model in p['models']:
        values = []
        for target, reference in ((300, 300), (600, 300), (600, 600), (300, 600)):
            selected = sorted([r for r in records if r['case']['model'] == model
                and r['case']['target'] == target and r['case']['reference_temperature'] == reference],
                key=lambda r: r['case']['replica'])
            if [r['case']['replica'] for r in selected] != list(range(8)):
                raise ValueError('eight original parents at each state required')
            values.append([[r['components_GPa'][key] for r in selected] for key in LABELS])
        paths.append(dict(model=model, decomposition=component_paths(values, LABELS)))
    report = dict(schema='matterweave-copper-mechanism-v1', paths=paths,
        original_archive_analysis_sha256=digest(data/'analysis.json'),
        analysis_protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__),
        cases=64, primary_configurations=3072, new_independent_parents=0,
        case_sha256={str(path.relative_to(out)): digest(path) for path in sorted((out/'cases').glob('*.gz'))},
        maximum_closure_error_eV=max(r['maximum_closure_error_eV'] for r in records),
        maximum_gauge_error_eV=max(r['maximum_gauge_error_eV'] for r in records),
        scope='Exploratory split of original [64,160) ps data, with AB/CD covariance. '
            'D and R are invariant under the stated single-element EAM gauges, not unique electronic or phonon mechanisms.')
    write_json(out/'analysis.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2); args = parser.parse_args()
    analyze(args.data.resolve(), args.out.resolve(), args.workers)
