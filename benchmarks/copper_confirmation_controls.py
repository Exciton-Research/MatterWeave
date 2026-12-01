#!/usr/bin/env python3
"""Fixed-phase copper timestep controls and serial EAM timing pairs."""
import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

import numpy as np
from benchmarks.copper_confirmation import ROOT, PROTOCOL
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.native_physics import write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, EAM, State
from matterweave.array_md import periodic_md

KB = 8.617343e-5
GPA = 160.2176634
LAMMPS_PRESSURE = 1602176.5


def saved_state(data, side):
    folder = data/'raw'/f'cu-confirm-{4*side**3}-T300-r0'
    verify_case(folder)
    with np.load(folder/'branch-state.npz') as saved:
        x, v = saved['positions'].copy(), saved['velocities'].copy()
        cell = Cell(tuple(saved['lengths']))
    return State(tuple(range(len(x))), (63.55*AMU_TO_EV_PS2_PER_A2,)*len(x), x, v, cell, types=(1,)*len(x), removed_dof=3)


def native_worker(data, side, potential, dt, steps, out, stride, backend='numpy', geometry='base'):
    state = saved_state(data, side)
    if geometry == 'simple_xy_shear':
        deformation = np.eye(3); deformation[0, 1] = .005
        state = replace(state, positions=np.asarray(state.positions)@deformation.T,
                        cell=Cell(state.cell.lengths, (.005*state.cell.lengths[1], 0., 0.)))
    model = replace(EAM.from_funcfl(potential, element='Cu'), array_backend=backend)
    rows = []; first = None; maximum = 0.
    start, cpu = time.perf_counter(), time.process_time()
    for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses, types=state.types,
                             potentials=(model,), dt=dt, steps=steps, pressure=True):
        energy = frame.potential_energy+frame.kinetic_energy
        first = energy if first is None else first
        maximum = max(maximum, abs(energy-first)/len(state.ids))
        if frame.step % stride == 0 or frame.step == steps:
            rows.append((frame.step, frame.potential_energy, frame.kinetic_energy, energy,
                         2*frame.kinetic_energy/((3*len(state.ids)-3)*KB), frame.pressure_tensor.scalar*GPA, state.cell.volume))
    elapsed, cpu_elapsed = time.perf_counter()-start, time.process_time()-cpu
    with (out/'observations.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('step', 'potential_eV', 'kinetic_eV', 'total_eV', 'temperature_K', 'pressure_GPa', 'volume_A3')); writer.writerows(rows)
    result = dict(engine='native', backend=backend, geometry=geometry, particles=len(state.ids), steps=steps, dt_ps=dt,
                  integration_seconds=elapsed, integration_cpu_seconds=cpu_elapsed,
                  process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  maximum_all_step_energy_drift_eV_per_atom=maximum, steps_per_second=steps/elapsed)
    write_json(out/'measurement.json', result)
    return result
def source_run(data, side, potential, lmp, dt, steps, out, stride):
    state = saved_state(data, side)
    write_data(out/"system.data", replace(state, masses=(63.55,)*len(state.ids)), {})
    commands = ["units metal", "atom_style full", "boundary p p p", "atom_modify sort 0 0", "read_data system.data",
        "pair_style eam", f'pair_coeff * * "{potential}"', "neighbor .3 bin", "neigh_modify every 1 delay 0 check yes",
        "compute full all temp", "compute_modify full extra/dof 3", "compute tensor all pressure full", "compute energy all pe",
        "fix move all nve", f"fix measure all ave/time 1 {stride} {stride} c_energy c_tensor", f"timestep {dt}",
        "thermo_style custom step pe ke etotal c_full c_tensor vol", "thermo_modify norm no format float %.17g", f"thermo {stride}", f"run {steps}"]
    (out/"in.run").write_text("\n".join(commands)+"\n")
    run = subprocess.run(["/usr/bin/time", "-f", "%M %e %U %S", "-o", "process-time.txt", str(lmp), "-in", "in.run", "-log", "none"], cwd=out,
                         capture_output=True, text=True)
    (out/"screen.txt").write_text(run.stdout+run.stderr)
    if run.returncode:
        raise RuntimeError(run.stdout[-3000:]+run.stderr)
    loop = re.search(r"Loop time of ([0-9.eE+-]+) on (\d+) procs for (\d+) steps", run.stdout)
    if loop is None or int(loop[2]) != 1 or int(loop[3]) != steps:
        raise ValueError("source timing line is missing or not a single-process run")
    elapsed = float(loop[1]); rss, wall, user, system = map(float, (out/"process-time.txt").read_text().split())
    rows = []
    reading = False
    for line in run.stdout.splitlines():
        fields = line.split()
        if fields[:4] == ["Step", "PotEng", "KinEng", "TotEng"]:
            reading = True
        elif fields[:2] == ["Loop", "time"]:
            reading = False
        elif reading and len(fields) == 7 and fields[0].isdigit():
            step, pe, ke, total, temp, pressure, volume = map(float, fields)
            rows.append((int(step), pe, ke, total, temp, pressure/LAMMPS_PRESSURE*GPA, volume))
    if len(rows) != steps//stride+1:
        raise ValueError("source observation cadence differs")
    with (out/"observations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "potential_eV", "kinetic_eV", "total_eV", "temperature_K", "pressure_GPa", "volume_A3")); writer.writerows(rows)
    record = dict(engine="lammps", particles=len(state.ids), steps=steps, dt_ps=dt, integration_seconds=elapsed,
                  process_peak_rss_KiB=rss, process_wall_seconds=wall, process_user_seconds=user, process_system_seconds=system,
                  steps_per_second=steps/elapsed)
    write_json(out/"measurement.json", record)
    return record


def pair(data, side, potential, lmp, dt, steps, out, stride, reverse=False, probe=False, geometry='base'):
    out.mkdir(parents=True, exist_ok=False)
    order = ['reference', 'numpy'] if probe else ['native', 'lammps']
    if reverse:
        order.reverse()
    records = {}
    for engine in order:
        folder = out/engine; folder.mkdir()
        if engine != 'lammps':
            args = [sys.executable, '-m', 'benchmarks.copper_confirmation_controls', 'worker', '--data', str(data),
                    '--side', str(side), '--potential', str(potential), '--dt', str(dt), '--steps', str(steps),
                    '--out', str(folder), '--stride', str(stride), '--backend', engine if probe else 'numpy', '--geometry', geometry]
            run = subprocess.run(args, capture_output=True, text=True, timeout=1800)
            (folder/'screen.txt').write_text(run.stdout+run.stderr, encoding='ascii')
            if run.returncode:
                raise RuntimeError(run.stderr[-4000:])
            record = json.loads((folder/'measurement.json').read_text())
        else:
            record = source_run(data, side, potential, lmp, dt, steps, folder, stride)
        with (folder/'observations.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        energies = np.array([float(row['total_eV']) for row in rows]); times = np.array([int(row['step'])*dt for row in rows])
        if len(rows) != steps//stride+1 or not np.isfinite(energies).all():
            raise ValueError('incomplete or nonfinite control observations')
        record.update(maximum_recorded_energy_drift_eV_per_atom=float(max(abs(energies-energies[0]))/(4*side**3)),
                      recorded_energy_slope_eV_per_atom_ps=float(np.polyfit(times, energies/(4*side**3), 1)[0]))
        write_json(folder/'measurement.json', record); records[engine] = record
    if probe:
        ratio = records['numpy']['steps_per_second']/records['reference']['steps_per_second']
    else:
        ratio = records['lammps']['steps_per_second']/records['native']['steps_per_second']
    result = dict(particles=4*side**3, dt_ps=dt, steps=steps, geometry=geometry, order=order, engines=records, throughput_ratio=ratio,
                  source_sha256={str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write_json(out/'result.json', result)
    print(json.dumps(dict(case=out.name, ratio=ratio)), flush=True)
    return result


def collect(kind, data, out, lmp, potential):
    p = json.loads(PROTOCOL.read_text()); env = json.loads((data/'environment.json').read_text())
    program = Path(__file__)
    if subprocess.check_output(['git', 'show', 'HEAD:'+str(program.relative_to(ROOT))], cwd=ROOT) != program.read_bytes():
        raise ValueError('commit controls before collecting timings')
    if env['protocol_sha256'] != digest(PROTOCOL) or env['potential_sha256'] != digest(potential) or env['lammps_sha256'] != digest(lmp):
        raise ValueError('control protocol, potential or executable differs from production')
    runtime = {str(path.relative_to(ROOT)): digest(path) for path in sorted((ROOT/'matterweave').glob('*.py'))}
    if runtime != env['runtime_sha256']:
        raise ValueError('runtime differs from production')
    for phase in ('npt', 'nvt'):
        receipt = json.loads((data/(phase+'-collection.json')).read_text())
        if receipt['failed'] or any(row['status'] != 'completed' for row in receipt['cases']):
            raise ValueError('finish successful production before isolated controls')
    out.mkdir(parents=True, exist_ok=False)
    affinity = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {affinity[0]})
    write_json(out/'environment.json', dict(kind=kind, environment=provenance(), available_affinity=affinity, pinned_cpu=affinity[0],
        program_sha256=digest(program), production_environment_sha256=digest(data/'environment.json'), runtime_sha256=runtime,
        helper_sha256={name: digest(ROOT/name) for name in ('benchmarks/copper_confirmation_analysis.py', 'benchmarks/native_physics.py')},
        note='Shared, unreserved host. Serial pairs, one process/thread. Includes force initialization/public frames; excludes model loading and output. Source Loop excludes setup; source energy/pressure measured every step.'))
    results = []
    if kind == 'timestep':
        spec = p['timestep_controls']
        cases = [(side, dt, round(spec['duration_ps']/dt), round(spec['observation_ps']/dt), 'base') for side in spec['supercells'] for dt in spec['timesteps_ps']]
    elif kind == 'timing':
        spec = p['throughput']; cases = [(side, spec['dt_ps'], spec['steps'], 50, 'base') for trial in range(spec['repeats']) for side in spec['supercells']]
    else:
        spec = p['backend_probe']; cases = [(spec['supercell'], p['dt_ps'], spec['steps'], 10, mode) for trial in range(spec['repeats']) for mode in spec['geometries']]
    for index, (side, dt, steps, stride, mode) in enumerate(cases):
        folder = out/f'{index:02d}-N{4*side**3}-dt{dt:g}-{mode}'
        reverse = bool((index//len(spec['geometries']) if kind == 'backend' else index) % 2)
        results.append(pair(data, side, potential, lmp, dt, steps, folder, stride, reverse=reverse, probe=kind == 'backend', geometry=mode))
    write_json(out/'results.json', dict(kind=kind, planned=len(cases), cases=results, environment_sha256=digest(out/'environment.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('worker', 'timestep', 'timing', 'backend'))
    for name in ('data', 'out', 'lmp', 'potential'):
        parser.add_argument('--'+name, type=Path, required=name != 'lmp')
    parser.add_argument('--side', type=int); parser.add_argument('--dt', type=float); parser.add_argument('--steps', type=int)
    parser.add_argument('--stride', type=int, default=10); parser.add_argument('--backend', default='numpy'); parser.add_argument('--geometry', default='base')
    a = parser.parse_args()
    if a.kind == 'worker':
        native_worker(a.data.resolve(), a.side, a.potential.resolve(), a.dt, a.steps, a.out.resolve(), a.stride, a.backend, a.geometry)
    else:
        collect(a.kind, a.data.resolve(), a.out.resolve(), a.lmp.resolve(), a.potential.resolve())
