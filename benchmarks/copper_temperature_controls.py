#!/usr/bin/env python3
"""Fixed-phase timestep controls and isolated copper trajectory throughput."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

import numpy as np

from benchmarks.copper_temperature import ROOT, PROTOCOL, initial, snapshot, recovered, KB, GPA, LAMMPS_PRESSURE
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.native_physics import write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, EAM, State
from matterweave.array_md import periodic_md


def saved_state(data, side):
    name = f"cu-{4*side**3}-T300-r0"
    folder = data/"raw"/name
    if recovered(folder) is None:
        raise ValueError("verified completed parent phase is required")
    with np.load(folder/"branch-state.npz") as saved:
        positions, velocities = saved["positions"].copy(), saved["velocities"].copy()
        cell = Cell(tuple(saved["lengths"]))
    return State(tuple(range(len(positions))), (63.55*AMU_TO_EV_PS2_PER_A2,)*len(positions), positions,
                 velocities, cell, types=(1,)*len(positions))


def native_worker(data, side, potential, dt, steps, out):
    state = saved_state(data, side)
    model = EAM.from_funcfl(potential, element="Cu")
    rows = []
    start, cpu = time.perf_counter(), time.process_time()
    maximum_all_steps, first = 0., None
    for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses, types=state.types,
                             potentials=(model,), dt=dt, steps=steps, pressure=True):
        energy = frame.potential_energy+frame.kinetic_energy
        first = energy if first is None else first
        maximum_all_steps = max(maximum_all_steps, abs(energy-first)/len(state.ids))
        if frame.step % 10 == 0 or frame.step == steps:
            rows.append((frame.step, frame.potential_energy, frame.kinetic_energy, energy,
                         2*frame.kinetic_energy/(3*len(state.ids)*KB), frame.pressure_tensor.scalar*GPA, state.cell.volume))
    elapsed, cpu_elapsed = time.perf_counter()-start, time.process_time()-cpu
    with (out/"observations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "potential_eV", "kinetic_eV", "total_eV", "temperature_K", "pressure_GPa", "volume_A3")); writer.writerows(rows)
    record = dict(engine="native", particles=len(state.ids), steps=steps, dt_ps=dt, integration_seconds=elapsed,
                  integration_cpu_seconds=cpu_elapsed, process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  maximum_all_step_energy_drift_eV_per_atom=maximum_all_steps, steps_per_second=steps/elapsed)
    write_json(out/"measurement.json", record)
    return record


def source_run(data, side, potential, lmp, dt, steps, out):
    state = saved_state(data, side)
    write_data(out/"system.data", replace(state, masses=(63.55,)*len(state.ids)), {})
    commands = ["units metal", "atom_style full", "boundary p p p", "atom_modify sort 0 0", "read_data system.data",
        "pair_style eam", f'pair_coeff * * "{potential}"', "neighbor .3 bin", "neigh_modify every 1 delay 0 check yes",
        "compute full all temp", "compute_modify full extra/dof 0", "compute tensor all pressure full", "compute energy all pe",
        "fix move all nve", "fix measure all ave/time 1 10 10 c_energy c_tensor", f"timestep {dt}",
        "thermo_style custom step pe ke etotal c_full c_tensor vol", "thermo_modify norm no format float %.17g", "thermo 10", f"run {steps}"]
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
    if len(rows) != steps//10+1:
        raise ValueError("source observation cadence differs")
    with (out/"observations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("step", "potential_eV", "kinetic_eV", "total_eV", "temperature_K", "pressure_GPa", "volume_A3")); writer.writerows(rows)
    record = dict(engine="lammps", particles=len(state.ids), steps=steps, dt_ps=dt, integration_seconds=elapsed,
                  process_peak_rss_KiB=rss, process_wall_seconds=wall, process_user_seconds=user, process_system_seconds=system,
                  steps_per_second=steps/elapsed)
    write_json(out/"measurement.json", record)
    return record


def pair_job(data, side, potential, lmp, dt, steps, out, reverse=False):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for engine in (("lammps", "native") if reverse else ("native", "lammps")):
        folder = out/engine; folder.mkdir()
        if engine == "native":
            arguments = [sys.executable, "-m", "benchmarks.copper_temperature_controls", "worker", "--data", str(data), "--side", str(side),
                         "--potential", str(potential), "--dt", str(dt), "--steps", str(steps), "--out", str(folder)]
            run = subprocess.run(arguments, capture_output=True, text=True)
            (folder/"screen.txt").write_text(run.stdout+run.stderr)
            if run.returncode:
                raise RuntimeError(run.stderr[-3000:])
            record = json.loads((folder/"measurement.json").read_text())
        else:
            record = source_run(data, side, potential, lmp, dt, steps, folder)
        with (folder/"observations.csv").open() as stream:
            observed = list(csv.DictReader(stream))
        energies = np.array([float(row["total_eV"]) for row in observed])
        times = np.array([int(row["step"])*dt for row in observed])
        record["maximum_recorded_energy_drift_eV_per_atom"] = float(np.max(abs(energies-energies[0]))/(4*side**3))
        record["recorded_energy_slope_eV_per_atom_ps"] = float(np.polyfit(times, energies/(4*side**3), 1)[0])
        write_json(folder/"measurement.json", record)
        records[engine] = record
    result = dict(particles=4*side**3, dt_ps=dt, steps=steps, order=list(records), engines=records,
                  lammps_over_native_throughput=records["lammps"]["steps_per_second"]/records["native"]["steps_per_second"],
                  source_sha256={str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()})
    write_json(out/"result.json", result)
    print(json.dumps(dict(case=out.name, native_seconds=records["native"]["integration_seconds"], lammps_seconds=records["lammps"]["integration_seconds"])), flush=True)
    return result


def collect(kind, data, out, lmp, potential, workers):
    settings = json.loads(PROTOCOL.read_text())
    name = str(Path(__file__).resolve().relative_to(ROOT))
    if subprocess.check_output(["git", "show", "HEAD:"+name], cwd=ROOT) != Path(__file__).read_bytes():
        raise ValueError("commit the control program before collection")
    source = json.loads((data/"environment.json").read_text())
    if source["protocol_sha256"] != digest(PROTOCOL) or digest(potential) != settings["potential_sha256"]:
        raise ValueError("control protocol or potential differs from production")
    for phase in (("npt", "nvt") if kind == "timing" else ("npt",)):
        if json.loads((data/(phase+"-collection.json")).read_text())["failed"]:
            raise ValueError("complete successful production before controls")
    out.mkdir(parents=True, exist_ok=False)
    if kind == "timing" and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    write_json(out/"environment.json", dict(environment=provenance(), program_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
        lammps_sha256=digest(lmp), source_environment_sha256=digest(data/"environment.json"), kind=kind,
        timing_limits="Native public frame API with pressure/energy every step, excludes file output and model loading. Source loop requests pressure/energy every step with ave/time, thermo every 10, excludes setup. Same initial phase and one process/thread; no general engine speed or memory scaling claim."))
    jobs = []
    if kind == "drift":
        config = settings["timestep_controls"]
        for side in config["supercells"]:
            for dt in config["timesteps_ps"]:
                jobs.append((str(data), side, str(potential), str(lmp), dt, round(config["nve_duration_ps"]/dt), str(out/f"N{4*side**3}-dt{dt}")))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(pair_job, *args) for args in jobs]
            results = [future.result() for future in futures]
    else:
        config = settings["throughput"]; results = []
        for trial in range(config["repeats"]):
            for side in config["supercells"]:
                results.append(pair_job(str(data), side, str(potential), str(lmp), config["dt_ps"], config["steps"],
                                        str(out/f"N{4*side**3}-trial{trial}"), reverse=bool(trial % 2)))
    write_json(out/"results.json", dict(kind=kind, cases=results, planned=len(results), failed=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("drift", "timing", "worker"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--potential", required=True, type=Path)
    parser.add_argument("--lmp", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--side", type=int)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.kind == "worker":
        native_worker(args.data.resolve(), args.side, args.potential.resolve(), args.dt, args.steps, args.out.resolve())
    else:
        collect(args.kind, args.data.resolve(), args.out.resolve(), args.lmp.resolve(), args.potential.resolve(), args.workers)


if __name__ == "__main__":
    main()
