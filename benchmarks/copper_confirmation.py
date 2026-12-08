#!/usr/bin/env python3
"""Collect the frozen zero-momentum copper temperature and volume confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks.copper_elasticity import state_for
from benchmarks.copper_temperature import snapshot, strain_state
from benchmarks.native_physics import write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, EAM, IsotropicNPT, Langevin, State
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from matterweave.trajectory import write_dump_frame

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/protocols/copper-confirmation-protocol.json'
FIELDS = ('step', 'potential', 'kinetic', 'total', 'temperature', 'internal_temperature', 'full_temperature',
          'pressure', 'lattice', 'volume', 'pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz',
          'com_kinetic_fraction', 'com_px', 'com_py', 'com_pz')
HELPERS = ('benchmarks/copper_temperature.py', 'benchmarks/copper_elasticity.py', 'benchmarks/native_physics.py',
           'benchmarks/angular_metals.py', 'benchmarks/research_followup.py', 'benchmarks/reference_throughput.py')


def roots(settings):
    return [dict(side=side, particles=4*side**3, target=temperature, replica=replica,
                 seed=settings['seed_base']+100000*index+1000*side+replica,
                 name=f'cu-confirm-{4*side**3}-T{temperature}-r{replica}')
            for index, temperature in enumerate(settings['temperatures_K'])
            for side in settings['supercells'] for replica in range(settings['replicas'])]


def branches(settings):
    result = []
    for root in roots(settings):
        for h in ([settings['nvt']['strain'], settings['secondary_strain']['strain']]
                  if root['side'] == settings['secondary_strain']['supercell'] and root['replica'] == 0
                  else [settings['nvt']['strain']]):
            for mode in settings['nvt']['modes']:
                for sign in (-1, 1):
                    result.append(dict(root, root_name=root['name'], reference='own_npt_volume', mode=mode,
                        amount=sign*h, amplitude=h, bath_seed=root['seed']+900000,
                        name=f"{root['name']}-{mode}-{sign*h:+g}"))
        fixed = settings['fixed_volume']
        if root['side'] == fixed['supercell'] and root['target'] == fixed['reference_temperature_K']:
            for mode in settings['nvt']['modes']:
                for sign in (-1, 1):
                    h = settings['nvt']['strain']
                    result.append(dict(root, root_name=root['name'], target=fixed['target_temperature_K'],
                        reference='cold_npt_volume', reference_temperature=fixed['reference_temperature_K'], mode=mode,
                        amount=sign*h, amplitude=h, bath_seed=root['seed']+1700000,
                        name=f"{root['name']}-fixedV-T{fixed['target_temperature_K']}-{mode}-{sign*h:+g}"))
    return result


def initial(case, settings):
    state = state_for(case['side'], settings['initial_lattice_A'])
    rng = np.random.default_rng(case['seed'])
    x = np.asarray(state.positions)+rng.uniform(-settings['initial_displacement_A'], settings['initial_displacement_A'], (len(state.ids), 3))
    mass = 63.55*settings['units']['amu_to_eV_ps2_per_A2']
    v = rng.normal(0., np.sqrt(settings['units']['kb_eV_per_K']*case['target']/mass), x.shape)
    v -= v.mean(axis=0)
    return replace(state, positions=x, velocities=v, masses=(mass,)*len(state.ids), removed_dof=3)


def metadata(case, settings, ensemble):
    units = dict(temperature='K', internal_temperature='K', full_temperature='K', potential='eV', kinetic='eV', total='eV',
                 pressure='GPa', lattice='angstrom', volume='angstrom^3', com_kinetic_fraction='fraction')
    units.update({key: 'GPa' for key in ('pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz')})
    units.update({key: 'eV ps/angstrom' for key in ('com_px', 'com_py', 'com_pz')})
    return dict(status='running', dt=settings['dt_ps'], time_unit='ps', ensemble=ensemble, case=case, units=units,
        thermal_dof=3*case['particles']-3, extra_dof=3, particles=case['particles'], target_temperature=case['target'],
        sampling=dict(momentum='initial mass-weighted projection; zero net Langevin random force in NVT',
                      thermal_dof=3*case['particles']-3, temperature_kind='3N-3 velocity degrees of freedom',
                      independent_root=case.get('root_name', case['name'])),
        observables=dict(internal_temperature='Internal temperature', full_temperature='Full 3N temperature',
                         com_kinetic_fraction='COM kinetic fraction'),
        video_title=f"FCC copper | target {case['target']} K | {case['particles']} atoms | {ensemble}",
        note='Classical Cu_u3.eam, zero initial center momentum, 3N-3 thermal degrees. Bounds do not certify equilibration.')


def native_row(frame, case, settings):
    unit = settings['units']; n = case['particles']; g = 3*n-3
    mass = 63.55*unit['amu_to_eV_ps2_per_A2']
    momentum = mass*frame.velocities.sum(axis=0)
    com = float(momentum@momentum)/(2*n*mass)
    kinetic = frame.kinetic_energy
    tensor = np.asarray(frame.pressure_tensor)*unit['GPa_per_eV_per_A3']
    volume = snapshot(frame).cell.volume
    return (frame.step, frame.potential_energy, kinetic, frame.potential_energy+kinetic,
            2*kinetic/(g*unit['kb_eV_per_K']), 2*(kinetic-com)/(g*unit['kb_eV_per_K']),
            2*kinetic/(3*n*unit['kb_eV_per_K']), float(np.mean(tensor[:3])), volume**(1/3)/case['side'], volume,
            *tensor, com/kinetic if kinetic else 0., *momentum)


def run_native(folder, state, model, case, settings, ensemble):
    dt = settings['dt_ps']; params = settings[ensemble.lower()]
    steps = round(params['duration_ps']/dt)
    options = dict(npt=IsotropicNPT(case['target']*settings['units']['kb_eV_per_K'], 0., params['tdamp_ps'], params['pdamp_ps'],
                  tchain=params['tchain'], pchain=params['pchain'], mtk=True, extra_dof=3)) if ensemble == 'NPT' else dict(
                  thermostat=Langevin(case['target']*settings['units']['kb_eV_per_K'], params['langevin_damp_ps'],
                                      case['bath_seed'], zero=True, extra_dof=3))
    record = metadata(case, settings, ensemble); write_json(folder/'run.json', record)
    coordinates = case['name'] in settings['recordings']['cases']
    observe, stride = round(settings['observation_ps']/dt), round(settings['trajectory_ps']/dt)
    start = time.perf_counter()
    with gzip.open(folder/'energies.csv.gz', 'wt', encoding='ascii', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(FIELDS)
        dump = gzip.open(folder/'trajectory.dump.gz', 'wt', encoding='ascii') if coordinates else None
        try:
            for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses,
                                     types=state.types, potentials=(model,), dt=dt, steps=steps, pressure=True, **options):
                if frame.step % observe == 0 or frame.step == steps:
                    writer.writerow(native_row(frame, case, settings))
                if dump and (frame.step % stride == 0 or frame.step == steps):
                    write_dump_frame(dump, frame, frame.forces, frame.settings.box)
        finally:
            if dump:
                dump.close()
    elapsed = time.perf_counter()-start
    save_checkpoint(folder/'checkpoint.npz', frame)
    record.update(status='completed', elapsed_seconds=elapsed); write_json(folder/'run.json', record)
    return snapshot(frame), elapsed


def run_source(folder, state, case, settings, lmp, potential, ensemble):
    folder.mkdir(parents=True, exist_ok=False)
    write_data(folder/'system.data', replace(state, masses=(63.55,)*len(state.ids)), {})
    dt = settings['dt_ps']; params = settings[ensemble.lower()]; units = settings['units']
    if ensemble == 'NPT':
        bath = (f"fix bath all npt temp {case['target']} {case['target']} {params['tdamp_ps']} iso 0 0 {params['pdamp_ps']} "
                f"tchain {params['tchain']} pchain {params['pchain']} mtk yes fixedpoint 0 0 0")
        fixes = [bath, 'fix_modify bath temp full press tensor']
    else:
        fixes = ['fix move all nve', f"fix bath all langevin {case['target']} {case['target']} {params['langevin_damp_ps']} {case['bath_seed']} zero yes"]
    columns = 'step pe ke etotal c_completed_temp c_completed_pressure vol lx ly lz '+\
              ' '.join(f'c_completed_pressure[{i}]' for i in range(1, 7))+' c_velocity_sum[1] c_velocity_sum[2] c_velocity_sum[3]'
    steps = round(params['duration_ps']/dt)
    commands = ['units metal', 'atom_style full', 'boundary p p p', 'atom_modify sort 0 0', 'read_data system.data',
                'pair_style eam', f'pair_coeff * * "{potential}"', 'neighbor .3 bin', 'neigh_modify every 1 delay 0 check yes',
                'compute full all temp', 'compute_modify full extra/dof 3', 'compute tensor all pressure full', *fixes,
                'compute completed_temp all temp', 'compute_modify completed_temp extra/dof 3',
                'compute completed_pressure all pressure completed_temp', 'compute velocity_sum all reduce sum vx vy vz',
                f'timestep {dt}', 'thermo_style custom '+columns, 'thermo_modify norm no format float %.17g',
                f"thermo {round(settings['observation_ps']/dt)}", f'run {steps}']
    (folder/'in.run').write_text('\n'.join(commands)+'\n', encoding='ascii')
    start = time.perf_counter()
    result = subprocess.run([str(lmp), '-in', 'in.run', '-log', 'none'], cwd=folder, capture_output=True, text=True, timeout=600)
    (folder/'screen.txt').write_text(result.stdout+result.stderr, encoding='ascii')
    if result.returncode:
        raise RuntimeError(result.stdout[-4000:]+result.stderr)
    rows = []; reading = False
    n = case['particles']; g = 3*n-3; mass = 63.55*units['amu_to_eV_ps2_per_A2']
    for line in result.stdout.splitlines():
        values = line.split()
        if values[:4] == ['Step', 'PotEng', 'KinEng', 'TotEng']:
            reading = True
        elif values[:2] == ['Loop', 'time']:
            reading = False
        elif reading and len(values) == 19 and values[0].isdigit():
            a = list(map(float, values)); step, pe, ke, total, temperature, pressure, volume = a[:7]
            momentum = np.asarray(a[16:19])*mass; com = float(momentum@momentum)/(2*n*mass)
            if abs(temperature-2*ke/(g*units['kb_eV_per_K'])) > 1e-7:
                raise ValueError('source temperature normalization differs from the declared thermal count')
            tensor = np.asarray(a[10:16])/units['lammps_bar_per_eV_per_A3']*units['GPa_per_eV_per_A3']
            rows.append((int(step), pe, ke, total, temperature, 2*(ke-com)/(g*units['kb_eV_per_K']),
                         2*ke/(3*n*units['kb_eV_per_K']), pressure/units['lammps_bar_per_eV_per_A3']*units['GPa_per_eV_per_A3'],
                         volume**(1/3)/case['side'], volume, *tensor, com/ke if ke else 0., *momentum))
    if len(rows) != round(params['duration_ps']/settings['observation_ps'])+1:
        raise ValueError('source observation count differs from the protocol')
    with gzip.open(folder/'energies.csv.gz', 'wt', encoding='ascii', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(FIELDS); writer.writerows(rows)
    return time.perf_counter()-start


def verified(folder):
    path = folder/'complete.json'
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    for name, expected in record['sha256'].items():
        if digest(folder/name) != expected:
            raise ValueError('completed observation changed: '+str(folder/name))
    return record


def branch_initial(parent, case):
    state = strain_state(parent, case, case['mode'], case['amount'])
    if case['reference'] == 'cold_npt_volume':
        state = replace(state, velocities=np.asarray(state.velocities)*np.sqrt(case['target']/case['reference_temperature']))
    return replace(state, removed_dof=3)


def job(out, settings, case, lmp, potential):
    folder = Path(out)/'raw'/case['name']
    recovered = verified(folder)
    if recovered:
        return recovered
    folder.mkdir(parents=True, exist_ok=False)
    model = replace(EAM.from_funcfl(potential, element='Cu'), array_backend='numpy', skin=.3)
    ensemble = 'NVT' if 'mode' in case else 'NPT'
    if ensemble == 'NPT':
        state = initial(case, settings)
        write_json(folder/'initial.json', dict(positions=state.positions, velocities=state.velocities, masses=state.masses, cell=state.cell.lengths))
    else:
        parent = Path(out)/'raw'/case['root_name']
        if verified(parent) is None:
            raise ValueError('a verified NPT parent is required')
        # Reuse the independent affine cell construction of the first study.
        state = branch_initial(parent, case)
    final, elapsed = run_native(folder, state, model, case, settings, ensemble)
    if ensemble == 'NPT':
        with gzip.open(folder/'energies.csv.gz', 'rt', encoding='ascii') as stream:
            data = list(csv.DictReader(stream))
        primary = [float(row['lattice']) for row in data if settings['npt']['discard_ps'] <= int(row['step'])*settings['dt_ps'] < settings['npt']['duration_ps']]
        np.savez_compressed(folder/'branch-state.npz', positions=final.positions, velocities=final.velocities,
                            lengths=final.cell.lengths, mean_lattice=float(np.mean(primary)))
    source_seconds = run_source(folder/'lammps', state, case, settings, lmp, potential, ensemble)
    record = dict(case, status='completed', native_seconds=elapsed, source_seconds=source_seconds,
                  sha256={str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()})
    if ensemble == 'NVT':
        record['parent_sha256'] = digest(parent/'complete.json')
    write_json(folder/'complete.json', record)
    return record


def collect(kind, out, lmp, potential, workers, resume=False):
    settings = json.loads(PROTOCOL.read_text())
    for path in (PROTOCOL, Path(__file__), ROOT/'benchmarks/copper_momentum.py', *(ROOT/name for name in HELPERS)):
        name = str(path.relative_to(ROOT))
        if subprocess.check_output(['git', 'show', 'HEAD:'+name], cwd=ROOT) != path.read_bytes():
            raise ValueError('commit the protocol, collector and source helpers before collection')
    if digest(potential) != settings['potential_sha256']:
        raise ValueError('potential differs from the frozen protocol')
    pilot = kind == 'pilot'
    if pilot:
        settings = json.loads(json.dumps(settings)); settings['npt'].update(duration_ps=24., discard_ps=8.)
    runtime = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT/'matterweave').glob('*.py'))}
    tree = subprocess.check_output(['git', 'ls-tree', '-r', 'HEAD', '--', 'matterweave'], cwd=ROOT, text=True)
    blobs = {line.split('\t', 1)[1]: line.split('\t', 1)[0].split()[2] for line in tree.splitlines()
             if line.split('\t', 1)[1].endswith('.py')}
    actual_blobs = subprocess.check_output(['git', 'hash-object', '--no-filters', '--', *runtime], cwd=ROOT, text=True).splitlines()
    if set(blobs) != set(runtime) or any(blobs[name] != value for name, value in zip(runtime, actual_blobs, strict=True)):
        raise ValueError('commit every runtime module before collection')
    helpers = {name: digest(ROOT/name) for name in HELPERS}
    if not out.exists():
        out.mkdir(parents=True)
        write_json(out/'environment.json', dict(settings=settings, pilot=pilot, environment=provenance(),
            program_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL), runtime_sha256=runtime,
            helper_sha256=helpers,
            potential_sha256=digest(potential), lammps_sha256=digest(lmp),
            lammps_version=subprocess.check_output([str(lmp), '-h'], text=True).splitlines()[1]))
    elif not resume:
        raise ValueError('use a fresh output directory or explicitly resume a verified collection')
    environment = json.loads((out/'environment.json').read_text())
    if any(environment[key] != value for key, value in (('program_sha256', digest(__file__)),
           ('protocol_sha256', digest(PROTOCOL)), ('runtime_sha256', runtime), ('helper_sha256', helpers),
           ('lammps_sha256', digest(lmp)), ('pilot', pilot))):
        raise ValueError('collection definitions or runtime changed')
    selection = branches(settings) if kind == 'nvt' else roots(settings)
    if pilot:
        selection = [dict(row, name='pilot-'+row['name'], seed=row['seed']+100000000) for row in selection if row['replica'] == 0]
    selection = sorted(selection, key=lambda row: (-row['particles'], row['name']))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, str(out), settings, case, str(lmp), str(potential)): case for case in selection}
        for future in as_completed(futures):
            case = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = dict(case, status='failed', error=str(exc)); write_json(out/(case['name']+'-failure.json'), record)
            results.append(record)
            print(json.dumps(dict(name=case['name'], status=record['status'], error=record.get('error'))), flush=True)
    write_json(out/(kind+'-collection.json'), dict(planned=len(selection), failed=sum(row['status'] != 'completed' for row in results), cases=results))
    if any(row['status'] != 'completed' for row in results):
        raise ValueError('collection failures retained; inspect the original evidence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('pilot', 'npt', 'nvt'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--lmp', required=True, type=Path)
    parser.add_argument('--potential', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    collect(args.kind, args.out.resolve(), args.lmp.resolve(), args.potential.resolve(), args.workers, args.resume)
