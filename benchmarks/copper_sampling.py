#!/usr/bin/env python3
"""Collect the registered, conditional copper sampling follow-up."""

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

from benchmarks.reference_paths import lammps_potentials
from benchmarks.copper_elasticity import state_for
from benchmarks.copper_path import load_model, pair_commands
from benchmarks.copper_temperature import snapshot
from benchmarks.native_physics import write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, Langevin, NoseHoover
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/protocols/copper-sampling-protocol.json'
FIELDS = ('step', 'elapsed_ps', 'potential', 'kinetic', 'temperature', 'volume',
          'pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz', 'wxy', 'wyy')
HELPERS = ('benchmarks/copper_sampling.py', 'benchmarks/protocols/copper-sampling-protocol.json',
    'benchmarks/copper_path.py', 'benchmarks/copper_temperature.py',
    'benchmarks/copper_elasticity.py', 'benchmarks/native_physics.py',
    'benchmarks/research_followup.py')


def cases(p):
    result = []
    for state in p['states']:
        conditions = [(sampler, dt, 0., 6) for sampler, dt in p['source']['unstrained'][state]]
        for sampler, dt, amplitude in p['source']['mechanical'][state]:
            conditions.extend((sampler, dt, sign*amplitude, 6) for sign in (-1, 1))
        if state == p['source']['larger']['state']:
            conditions.extend(('nose_hoover', .002, gamma, 8) for gamma in (-.005, 0., .005))
        for replica in range(p['replicas']):
            for sampler, dt, gamma, side in conditions:
                seed = p['source']['seed_base']+100000*list(p['states']).index(state)+137*replica
                result.append(dict(engine='lammps', state=state, replica=replica,
                    sampler=sampler, dt_ps=dt, gamma=gamma, side=side, particles=4*side**3,
                    seed=seed, name=f'{state}-N{4*side**3}-{sampler}-dt{dt:g}-g{gamma:+g}-r{replica}'))
            result.append(dict(engine='native', state=state, replica=replica,
                sampler='langevin', dt_ps=.002, gamma=0., side=6, particles=864,
                seed=None, name=f'{state}-N864-continuation-r{replica}'))
    return result


def original_case(case, p):
    s = p['states'][case['state']]
    return f"cu-ensemble-mishin-N864-T{s['temperature_K']}-V{s['reference_temperature_K']}-r{case['replica']}-+0"


def checkpoint(case, p):
    return ROOT/p['baseline_archive']/'raw'/original_case(case, p)/'checkpoint.npz'


def initial_state(case, p):
    frame = next(iter(restart(checkpoint(case, p), steps=0, pressure=True)))
    state = snapshot(frame)
    if frame.step != 80000 or frame.settings.dt != .002:
        raise ValueError('Expected the original 160-ps checkpoint')
    if case['side'] != 6:
        lattice = state.cell.lengths[0]/6
        state = state_for(case['side'], lattice)
        rng = np.random.default_rng(case['seed']+700000)
        positions = np.asarray(state.positions)+rng.uniform(-.015, .015, (case['particles'], 3))
        mass = 63.55*p['units']['amu_to_eV_ps2_per_A2']
        scale = np.sqrt(p['states'][case['state']]['temperature_K']*p['units']['kb_eV_per_K']/mass)
        velocity = rng.normal(0., scale, positions.shape); velocity -= velocity.mean(axis=0)
        state = replace(state, masses=(mass,)*case['particles'], positions=positions, velocities=velocity)
    if case['gamma']:
        positions = np.asarray(state.positions).copy(); positions[:, 0] += case['gamma']*positions[:, 1]
        state = replace(state, positions=positions,
            cell=Cell(state.cell.lengths, (case['gamma']*state.cell.lengths[1], 0., 0.)))
    return state


def model(p):
    spec = p['model']; path = lammps_potentials()/spec['file']
    if digest(path) != spec['sha256']:
        raise ValueError('Potential changed')
    return load_model(path, spec)


def native_values(frame, elapsed, p):
    v = np.asarray(frame.velocities); mass = np.broadcast_to(frame.settings.masses, len(v))
    cell = frame.settings.cell or Cell(frame.settings.box)
    volume = cell.volume
    tensor = np.asarray(frame.pressure_tensor)
    wxy = tensor[3]*volume-np.sum(mass*v[:, 0]*v[:, 1])
    wyy = tensor[1]*volume-np.sum(mass*v[:, 1]**2)
    temperature = 2*frame.kinetic_energy/((3*len(v)-3)*p['units']['kb_eV_per_K'])
    return (frame.step, elapsed, frame.potential_energy, frame.kinetic_energy,
            temperature, volume, *(tensor*p['units']['GPa_per_eV_per_A3']), wxy, wyy)


def fresh_native(state, case, p, steps):
    temperature = p['states'][case['state']]['temperature_K']*p['units']['kb_eV_per_K']
    options = (dict(nvt=NoseHoover(temperature, .1, extra_dof=3)) if case['sampler']=='nose_hoover'
        else dict(thermostat=Langevin(temperature, .1, case['seed'], zero=True, extra_dof=3)))
    return periodic_md(state.positions, state.velocities, state.cell, masses=state.masses,
        types=state.types, potentials=(model(p),), dt=case['dt_ps'], steps=steps, pressure=True, **options)


def save_native(folder, case, p, *, duration=None, coordinates=None, fresh=False):
    dt = case['dt_ps']; duration = p['duration_ps'] if duration is None else duration
    stride = round(p['scalar_ps']/dt)
    coordinate_stride = round((p['configuration_ps'] if coordinates is None else coordinates)/dt)
    iterator = (fresh_native(initial_state(case, p), case, p, round(duration/dt)) if fresh
        else restart(checkpoint(case, p), steps=round(duration/dt), pressure=True))
    positions = []; steps = []; elapsed_values = []; rows = []; start = None
    with gzip.open(folder/'energies.csv.gz', 'wt', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream, lineterminator='\n'); writer.writerow(FIELDS)
        for frame in iterator:
            if start is None: start = frame.step
            local = frame.step-start; elapsed = local*dt
            if local % stride == 0:
                row = native_values(frame, elapsed, p); writer.writerow(row)
                if fresh: rows.append(row)
            if local % coordinate_stride == 0:
                positions.append(np.asarray(frame.positions).copy()); steps.append(frame.step); elapsed_values.append(elapsed)
    if not np.isclose(elapsed, duration, rtol=0., atol=1e-9):
        raise ValueError('Native duration differs')
    save_checkpoint(folder/'checkpoint.npz', frame)
    np.savez_compressed(folder/'configurations.npz', positions=positions, steps=steps,
        elapsed_ps=elapsed_values, lengths=(frame.settings.cell or Cell(frame.settings.box)).lengths, types=frame.types)
    return rows


def compress_original(path):
    payload = path.read_bytes(); target = path.with_name(path.name+'.gz')
    with target.open('xb') as stream: stream.write(gzip.compress(payload, mtime=0))
    if gzip.decompress(target.read_bytes()) != payload:
        raise ValueError('Compression changed original bytes')
    value = digest(path); path.unlink(); return value


def read_dump(path, case, p, folder):
    positions = []; steps = []; lengths = None
    with path.open() as stream:
        while True:
            line = stream.readline()
            if not line: break
            if line.strip() != 'ITEM: TIMESTEP': raise ValueError('Unexpected coordinate header')
            steps.append(int(stream.readline()))
            if stream.readline().strip() != 'ITEM: NUMBER OF ATOMS': raise ValueError('Missing coordinate count')
            if int(stream.readline()) != case['particles']: raise ValueError('Coordinate count differs')
            if stream.readline().strip() != 'ITEM: BOX BOUNDS pp pp pp': raise ValueError('Unstrained orthogonal cell required')
            bounds = [list(map(float, stream.readline().split())) for _ in range(3)]
            current = np.array([b-a for a,b in bounds])
            if lengths is not None and not np.allclose(current, lengths, rtol=1e-14, atol=0.):
                raise ValueError('Fixed source cell changed')
            lengths = current
            if stream.readline().strip() != 'ITEM: ATOMS id type xu yu zu': raise ValueError('Coordinate fields differ')
            a = np.array([list(map(float, stream.readline().split())) for _ in range(case['particles'])])
            if not np.array_equal(a[:,0], np.arange(1, case['particles']+1)) or not np.all(a[:,1]==1):
                raise ValueError('Sorted copper atom identities required')
            positions.append(a[:,2:5])
    np.savez_compressed(folder/'configurations.npz', positions=positions, steps=steps,
        elapsed_ps=np.asarray(steps)*case['dt_ps'], lengths=lengths, types=np.ones(case['particles'], dtype=int))


def source_run(folder, case, p, lmp, *, duration=None, coordinates=None):
    dt = case['dt_ps']; duration = p['duration_ps'] if duration is None else duration
    state = initial_state(case, p); temperature = p['states'][case['state']]['temperature_K']
    write_data(folder/'system.data', replace(state, masses=(63.55,)*case['particles']), {})
    fixes = ([f'fix bath all nvt temp {temperature} {temperature} .1 tchain 3 tloop 1', 'fix_modify bath temp full']
        if case['sampler']=='nose_hoover' else ['fix move all nve',
            f"fix bath all langevin {temperature} {temperature} .1 {case['seed']} zero yes"])
    columns = 'step pe ke c_full vol '+' '.join(f'c_tensor[{i}]' for i in range(1,7))+' c_potential[4] c_potential[2]'
    commands = ['units metal', 'atom_style full', 'boundary p p p', 'atom_modify sort 0 0', 'read_data system.data',
        *pair_commands(lammps_potentials()/p['model']['file'], p['model']),
        'neighbor .3 bin', 'neigh_modify every 1 delay 0 check yes',
        'compute full all temp', 'compute_modify full extra/dof 3',
        'compute tensor all pressure full', 'compute potential all pressure NULL virial', *fixes,
        f'timestep {dt}', 'thermo_style custom '+columns,
        'thermo_modify norm no format float %.17g', f"thermo {round(p['scalar_ps']/dt)}"]
    if case['gamma']==0:
        interval = p['configuration_ps'] if coordinates is None else coordinates
        commands += [f'dump coordinates all custom {round(interval/dt)} coordinates.dump id type xu yu zu',
                     'dump_modify coordinates sort id format float %.17g']
    commands += [f'run {round(duration/dt)}', 'write_restart checkpoint.lmp']
    (folder/'in.run').write_text('\n'.join(commands)+'\n', encoding='ascii')
    run = subprocess.run([str(lmp), '-in', 'in.run', '-log', 'none'], cwd=folder,
        capture_output=True, text=True, timeout=7200)
    (folder/'screen.txt').write_text(run.stdout+run.stderr, encoding='ascii')
    if run.returncode: raise RuntimeError(run.stdout[-3000:]+run.stderr)
    rows = []; reading = False; conversion = p['units']['GPa_per_eV_per_A3']/p['units']['lammps_bar_per_eV_per_A3']
    for line in run.stdout.splitlines():
        values = line.split()
        if values[:3]==['Step','PotEng','KinEng']: reading=True
        elif values[:2]==['Loop','time']: reading=False
        elif reading and len(values)==13 and values[0].isdigit():
            a = np.asarray(list(map(float, values))); step=int(a[0]); volume=a[4]
            rows.append((step,step*dt,*a[1:5],*(a[5:11]*conversion),
                a[11]*volume/p['units']['lammps_bar_per_eV_per_A3'],
                a[12]*volume/p['units']['lammps_bar_per_eV_per_A3']))
    expected = round(duration/p['scalar_ps'])+1
    if len(rows)!=expected or not np.isfinite(rows).all() or rows[-1][0]!=round(duration/dt):
        raise ValueError('Incomplete or nonfinite source scalar grid')
    with gzip.open(folder/'energies.csv.gz', 'wt', newline='', encoding='ascii') as stream:
        writer=csv.writer(stream, lineterminator='\n'); writer.writerow(FIELDS); writer.writerows(rows)
    original = {name:compress_original(folder/name) for name in ('system.data','screen.txt')}
    if case['gamma']==0:
        read_dump(folder/'coordinates.dump', case, p, folder)
        original['coordinates.dump']=compress_original(folder/'coordinates.dump')
    initial = native_values(next(iter(fresh_native(state, case, p, 0))),0.,p)
    error = float(np.max(abs(np.asarray(initial[2:])-np.asarray(rows[0][2:]))))
    if error>p['gates']['field_tolerance']:
        raise ValueError('Initial native/source physical fields differ: '+str(error))
    return rows, original, error


def verify_case(folder):
    receipt=json.loads((folder/'complete.json').read_text())
    for name, expected in receipt['sha256'].items():
        if digest(folder/name)!=expected: raise ValueError('Retained case changed: '+str(folder/name))
    return receipt


def job(out, case, p, lmp):
    folder=Path(out)/case['engine']/case['name']
    if (folder/'complete.json').exists(): return verify_case(folder)
    folder.mkdir(parents=True,exist_ok=False); started=time.perf_counter(); before=digest(checkpoint(case,p))
    original={}; initial_error=None
    if case['engine']=='native': save_native(folder,case,p)
    else: _,original,initial_error=source_run(folder,case,p,Path(lmp))
    if digest(checkpoint(case,p))!=before: raise ValueError('Input checkpoint changed')
    receipt=dict(case=case,passed=True,seconds=time.perf_counter()-started,
        parent_checkpoint_sha256=before,original_compressed_sha256=original,maximum_initial_field_difference=initial_error,
        sha256={str(f.relative_to(folder)):digest(f) for f in sorted(folder.iterdir()) if f.is_file()})
    write_json(folder/'complete.json',receipt); print(json.dumps(dict(completed=case['name'],engine=case['engine'])),flush=True)
    return receipt


def gate_cases(p):
    plan=[c for c in cases(p) if c['engine']=='lammps' and c['replica']==0]
    return [c for c in plan if c['gamma']==0 or
        (c['state']=='A' and (c['sampler']=='langevin' and abs(c['gamma'])==.0025 or c['sampler']=='nose_hoover')) or c['side']==8]


def gates(out,lmp):
    p=json.loads(PROTOCOL.read_text());out.mkdir(parents=True,exist_ok=False);records=[]
    for case in gate_cases(p):
        folder=out/case['name'];folder.mkdir()
        rows,_,initial_error=source_run(folder,case,p,lmp,duration=p['gates']['duration_ps'],coordinates=p['gates']['configuration_ps'])
        error=None
        if case['sampler']=='nose_hoover':
            target=folder/'native';target.mkdir()
            native=save_native(target,case,p,duration=p['gates']['duration_ps'],coordinates=p['gates']['configuration_ps'],fresh=True)
            error=float(np.max(abs(np.asarray(native)[:,2:]-np.asarray(rows)[:,2:])))
            if error>p['gates']['field_tolerance']: raise ValueError('NH deterministic trajectory differs: '+str(error))
        records.append(dict(case=case,passed=True,initial_error=initial_error,deterministic_NH_error=error))
    report=dict(passed=True,cases=records,protocol_sha256=digest(PROTOCOL),program_sha256=digest(__file__),
        lammps_sha256=digest(lmp),scope=p['gates']['scope'])
    write_json(out/'results.json',report);return report


def collect(out,lmp,gate_report,native_workers,source_workers,resume=False):
    p=json.loads(PROTOCOL.read_text());plan=cases(p)
    if len([c for c in plan if c['engine']=='native'])!=16 or len(plan)!=152 or len({(c['engine'],c['name']) for c in plan})!=152:
        raise ValueError('Registered case identities differ')
    helpers={name:digest(ROOT/name) for name in HELPERS}
    for name in helpers:
        if subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT)!=(ROOT/name).read_bytes():
            raise ValueError('Commit the registered collector before collection: '+name)
    gate=json.loads(gate_report.read_text())
    if (not gate['passed'] or gate['protocol_sha256']!=digest(PROTOCOL) or gate['program_sha256']!=digest(__file__) or
            gate['lammps_sha256']!=digest(lmp) or len(gate['cases'])!=len(gate_cases(p))):
        raise ValueError('Matching completed implementation gates required')
    runtime={f.name:digest(f) for f in (ROOT/'matterweave').glob('*.py')}
    old=json.loads((ROOT/'benchmarks/results/copper-path-validation/validation.json').read_text())
    if runtime!=old['runtime_sha256']: raise ValueError('Frozen runtime changed')
    stamp=dict(protocol=p,helpers_sha256=helpers,runtime_sha256=runtime,lammps_sha256=digest(lmp),
        gates_sha256=digest(gate_report),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        checkpoints={str(checkpoint(c,p).relative_to(ROOT)):digest(checkpoint(c,p)) for c in plan},
        execution=dict(native_workers=native_workers,source_workers=source_workers),environment=provenance())
    if out.exists():
        previous=json.loads((out/'environment.json').read_text())
        if not resume or any(previous[k]!=stamp[k] for k in ('protocol','helpers_sha256','runtime_sha256','lammps_sha256','gates_sha256','checkpoints')):
            raise ValueError('Fresh output or explicit unchanged resume required')
    else: out.mkdir(parents=True);write_json(out/'environment.json',stamp)
    failures=[]
    with ProcessPoolExecutor(max_workers=native_workers) as native_pool, ProcessPoolExecutor(max_workers=source_workers) as source_pool:
        futures={ (native_pool if c['engine']=='native' else source_pool).submit(job,str(out),c,p,str(lmp)):c for c in plan}
        for future in as_completed(futures):
            case=futures[future]
            try: future.result()
            except Exception as error:
                row=dict(case=case,error=str(error));failures.append(row);write_json(out/(case['engine']+'-'+case['name']+'-failure.json'),row)
    rows=[verify_case(out/c['engine']/c['name']) for c in plan if (out/c['engine']/c['name']/'complete.json').exists()]
    write_json(out/'collection.json',dict(planned=len(plan),completed=len(rows),failures=failures,cases=rows))
    if failures or len(rows)!=len(plan): raise ValueError('Incomplete diagnostic cohort; outcomes retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lmp',type=Path,required=True);parser.add_argument('--gates',type=Path)
    parser.add_argument('--run-gates',action='store_true');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--native-workers',type=int,default=16);parser.add_argument('--source-workers',type=int,default=8)
    a=parser.parse_args()
    if a.run_gates: gates(a.out.resolve(),a.lmp.resolve())
    elif a.gates is None: parser.error('--gates is required for collection')
    else: collect(a.out.resolve(),a.lmp.resolve(),a.gates.resolve(),a.native_workers,a.source_workers,a.resume)
