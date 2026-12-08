#!/usr/bin/env python3
"""Frozen targeted sampling and configurational shear-response experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import csv
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_path as prior
from benchmarks.copper_confirmation import FIELDS, native_row, metadata
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.copper_temperature import strain_state
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, Langevin
from matterweave.array_eam import _ArrayEAM
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint

ROOT = prior.ROOT
PROTOCOL = ROOT/'benchmarks/protocols/copper-response-protocol.json'


def cases(p):
    old = json.loads(prior.PROTOCOL.read_text())
    original = prior.cases(old)
    result = []
    for condition in p['conditions']:
        for replica in range(8):
            if condition['model'] == 'u3':
                root = next(c for c in original if c['campaign'] == 'convergence' and
                            c['ensemble'] == 'NVT' and c['side'] == 3 and c['target'] == condition['target'] and
                            c['mode'] == condition['mode'] and c['replica'] == replica)
                root = dict(root, parent_archive='baseline')
            else:
                root = next(c for c in original if c['campaign'] == 'mishin' and c['ensemble'] == 'NVT' and
                            c['target'] == c['reference_temperature'] == 600 and
                            c['mode'] == condition['mode'] and c['replica'] == replica)
            for profile in p['profiles']:
                for sign in (-1, 1):
                    result.append(dict(root, campaign='response', variant=profile['name'], phase='strain',
                        amount=sign*p['strain'], name=f"cu-response-{condition['name']}-{profile['name']}-r{replica}-{sign:+d}"))
            result.append(dict(root, campaign='response', variant='long', phase='fluctuation',
                mode='simple_xy_shear', amount=0., name=f"cu-response-{condition['name']}-unstrained-r{replica}"))
    if len({c['name'] for c in result}) != len(result):
        raise ValueError('duplicate experiment identity')
    return result


def settings(case, p):
    s = json.loads(json.dumps(p['settings']))
    s['dt_ps'] = next(v['dt_ps'] for v in p['profiles'] if v['name'] == case['variant'])
    s['nvt'].update(duration_ps=p['duration_ps'], discard_ps=p['discard_ps'])
    return s


def shear_curvature(model, types, h):
    """Independent energy derivatives along det(F)=1, F_xy=gamma.

    The returned Born term is U''/V along simple shear, including geometric
    prestress. It is not the Born term for Green strain.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError('positive finite strain increment required')
    evaluators = [_ArrayEAM(model, types) for _ in range(3)]

    def evaluate(positions, cell):
        if any(cell.tilts):
            raise ValueError('the reference cell must be orthogonal')
        values = []
        for gamma, evaluator in zip((-h, 0., h), evaluators):
            deformation = np.eye(3); deformation[0, 1] = gamma
            moved = np.asarray(positions)@deformation.T
            deformed = Cell(cell.lengths, (cell.lengths[1]*gamma, 0., 0.), cell.periodic)
            values.append(evaluator(moved, deformed, True))
        minus, center, plus = values
        return dict(energy=center.energy, derivative=(plus.energy-minus.energy)/(2*h),
                    curvature=(plus.energy-2*center.energy+minus.energy)/h**2,
                    virial_xy=center.virial[3], virial_yy=center.virial[1])
    return evaluate


def native(folder, state, model, case, s, p):
    dt = s['dt_ps']; steps = round(p['duration_ps']/dt)
    observe = round(s['observation_ps']/dt); born_stride = round(p['born_observation_ps']/dt)
    meta = dict(metadata(case, s, 'NVT'), model=case['model'],
                note='Conditional copper sampling control; original parent, cell and stream. No equilibration certificate.')
    write_json(folder/'run.json', meta)
    evaluator = shear_curvature(model, state.types, p['born_increment']) if case['phase'] == 'fluctuation' else None
    saved = []
    with gzip.open(folder/'energies.csv.gz', 'wt', newline='', encoding='ascii') as stream, \
            gzip.open(folder/'born.csv.gz', 'wt', newline='', encoding='ascii') as born:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(FIELDS)
        bw = csv.writer(born, lineterminator='\n')
        bw.writerow(('step','volume','curvature_eV','virial_xy_eV','virial_yy_eV','derivative_eV'))
        for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses,
                types=state.types, potentials=(model,), dt=dt, steps=steps, pressure=True,
                thermostat=Langevin(case['target']*s['units']['kb_eV_per_K'], .1, case['bath_seed'], zero=True, extra_dof=3)):
            if frame.step % observe == 0:
                writer.writerow(native_row(frame, case, s))
            if evaluator and frame.step % born_stride == 0:
                value = evaluator(frame.positions, state.cell)
                bw.writerow((frame.step,state.cell.volume,value['curvature'],value['virial_xy'],
                             value['virial_yy'],value['derivative']))
                if frame.step in (0, round(p['discard_ps']/dt), steps):
                    saved.append(np.asarray(frame.positions).copy())
    save_checkpoint(folder/'checkpoint.npz', frame)
    if evaluator:
        np.savez_compressed(folder/'curvature-configurations.npz', positions=saved, lengths=state.cell.lengths,
                            steps=(0, round(p['discard_ps']/dt), steps))
    write_json(folder/'run.json', dict(meta, status='completed'))


def job(out, p, case, lmp):
    folder = Path(out)/'raw'/case['name']
    if (folder/'complete.json').exists():
        return verify_case(folder)
    folder.mkdir(parents=True, exist_ok=False)
    parent = (prior.BASELINE if case['parent_archive'] == 'baseline' else ROOT/'benchmarks/results/copper-path')/'raw'/case['root_name']
    parent_receipt = verify_case(parent)
    s = settings(case, p); spec = p['models'][case['model']]
    potential = (lammps_potentials()/spec['file']).resolve()
    state = strain_state(parent, case, case['mode'], case['amount'])
    state = replace(state, velocities=np.asarray(state.velocities)*np.sqrt(case['target']/case['reference_temperature']), removed_dof=3)
    np.savez_compressed(folder/'initial.npz', positions=state.positions, velocities=state.velocities,
                        lengths=state.cell.lengths, tilts=state.cell.tilts)
    native(folder, state, prior.load_model(potential, spec), case, s, p)
    prior.source(folder/'lammps', state, case, s, Path(lmp), potential, spec)
    record = dict(case, status='completed', parent_sha256=digest(parent/'complete.json'),
        parent_identity=parent_receipt['name'], sha256={str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob('*')) if f.is_file()})
    write_json(folder/'complete.json', record)
    return record


def collect(out, lmp, workers, resume=False):
    p = json.loads(PROTOCOL.read_text())
    names = (str(PROTOCOL.relative_to(ROOT)), str(Path(__file__).relative_to(ROOT)),
             'benchmarks/copper_path.py', 'benchmarks/copper_temperature.py', 'benchmarks/copper_confirmation.py')
    dependencies = {name:digest(ROOT/name) for name in names}
    runtime = {str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'matterweave').glob('*.py'))}
    for name in (*dependencies, *runtime):
        if subprocess.check_output(['git','show','HEAD:'+name], cwd=ROOT) != (ROOT/name).read_bytes():
            raise ValueError('commit experiment definitions before production: '+name)
    for name, value in p['previous_archives'].items():
        if digest(ROOT/name) != value:
            raise ValueError('previous scientific result changed: '+name)
    for spec in p['models'].values():
        if digest(lammps_potentials()/spec['file']) != spec['sha256']:
            raise ValueError('potential changed')
    stamp = dict(settings=p, dependencies=dependencies, runtime_sha256=runtime, lammps_sha256=digest(lmp))
    if out.exists():
        if not resume or any(json.loads((out/'environment.json').read_text())[k] != v for k,v in stamp.items()):
            raise ValueError('fresh output or an unchanged explicit resume required')
    else:
        out.mkdir(parents=True); write_json(out/'environment.json', dict(stamp, environment=provenance()))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, str(out), p, c, str(lmp)):c for c in sorted(cases(p), key=lambda c:-c['particles'])}
        for future in as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(case, status='failed', error=str(exc)); write_json(out/(case['name']+'-failure.json'), result)
            results.append(result)
            print(json.dumps({k:result.get(k) for k in ('name','status','error')}), flush=True)
    write_json(out/'collection.json', dict(planned=len(cases(p)), failed=sum(r['status']!='completed' for r in results), cases=results))
    if any(r['status']!='completed' for r in results):
        raise ValueError('failed cases retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8); parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); collect(args.out.resolve(), args.lmp.resolve(), args.workers, args.resume)
