#!/usr/bin/env python3
"""Collect a frozen copper expansion and paired isothermal-elasticity study."""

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

from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.copper_elasticity import state_for, GPA, LAMMPS_PRESSURE
from benchmarks.native_physics import reference, write_data
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, EAM, IsotropicNPT, Langevin, State
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from matterweave.trajectory import write_dump_frame


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "benchmarks/protocols/copper-temperature-protocol.json"
KB = 8.617343e-5
FIELDS = ("step", "potential", "kinetic", "total", "temperature", "pressure", "lattice", "volume",
          "pxx", "pyy", "pzz", "pxy", "pxz", "pyz", "com_kinetic_fraction")


def cases(settings):
    return [dict(side=side, particles=4*side**3, target=temperature, replica=replica,
                 seed=settings["seed_base"]+10000*index+100*side+replica,
                 name=f"cu-{4*side**3}-T{temperature}-r{replica}")
            for index, temperature in enumerate(settings["temperatures_K"])
            for side in settings["supercells"] for replica in range(settings["replicas"])]


def initial(case, settings):
    state = state_for(case["side"], settings["initial_lattice_A"])
    mass = 63.55*AMU_TO_EV_PS2_PER_A2
    velocities = np.random.default_rng(case["seed"]).normal(0., np.sqrt(KB*case["target"]/mass), (len(state.ids), 3))
    return replace(state, velocities=velocities, masses=(mass,)*len(state.ids))


def npt_control(case, settings):
    values = settings["npt"]
    return IsotropicNPT(case["target"]*KB, 0., values["tdamp_ps"], values["pdamp_ps"],
                        tchain=values["tchain"], pchain=values["pchain"])


def metadata(case, dt, ensemble, **extra):
    return dict(status="running", dt=dt, time_unit="ps", ensemble=ensemble, case=case,
                units=dict(temperature="K", pressure="GPa", potential="eV", kinetic="eV", total="eV",
                           lattice="angstrom", volume="angstrom^3", pxx="GPa", pyy="GPa", pzz="GPa", pxy="GPa", pxz="GPa", pyz="GPa"),
                note="Classical FCC copper under Cu_u3.eam; recorded dynamics, 3N thermal degrees of freedom.",
                video_title=f"FCC copper | {case['target']} K | {case['particles']} atoms | {ensemble}", **extra)


def snapshot(frame):
    cell = frame.settings.cell or Cell(frame.settings.box)
    return State(tuple(range(len(frame.positions))), np.broadcast_to(frame.settings.masses, (len(frame.positions),)),
                 frame.positions, frame.velocities, cell, types=frame.types)


def row(frame, side):
    state = snapshot(frame)
    kinetic, n = frame.kinetic_energy, len(frame.positions)
    pressure = np.asarray(frame.pressure_tensor)*GPA
    center = np.mean(frame.velocities, axis=0)
    com = .5*sum(state.masses)*float(center@center)
    return (frame.step, frame.potential_energy, kinetic, frame.potential_energy+kinetic,
            2*kinetic/(3*n*KB), float(np.mean(pressure[:3])), state.cell.volume**(1/3)/side,
            state.cell.volume, *pressure, com/kinetic if kinetic else 0.)


def run_native(folder, state, model, case, settings, ensemble, *, coordinates=False, steps=None):
    dt = settings["dt_ps"]
    parameters = settings[ensemble.lower()]
    steps = round(parameters["duration_ps"]/dt) if steps is None else steps
    options = dict(npt=npt_control(case, settings)) if ensemble == "NPT" else dict(
        thermostat=Langevin(case["target"]*KB, parameters["langevin_damp_ps"], case["seed"]+900000))
    write_json(folder/"run.json", metadata(case, dt, ensemble))
    with gzip.open(folder/"energies.csv.gz", "wt", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream, lineterminator="\n"); writer.writerow(FIELDS)
        dump = gzip.open(folder/"trajectory.dump.gz", "wt", encoding="ascii") if coordinates else None
        observe = round(settings["observation_ps"]/dt)
        record = round(settings["trajectory_ps"]/dt)
        start = time.perf_counter()
        try:
            for frame in periodic_md(state.positions, state.velocities, state.cell, masses=state.masses,
                                     types=state.types, potentials=(model,), dt=dt, steps=steps, pressure=True, **options):
                if frame.step % observe == 0 or frame.step == steps:
                    writer.writerow(row(frame, case["side"]))
                if dump and (frame.step % record == 0 or frame.step == steps):
                    write_dump_frame(dump, frame, frame.forces, frame.settings.box)
        finally:
            if dump:
                dump.close()
    elapsed = time.perf_counter()-start
    save_checkpoint(folder/"checkpoint.npz", frame)
    current = metadata(case, dt, ensemble); current.update(status="completed", elapsed_seconds=elapsed)
    write_json(folder/"run.json", current)
    return snapshot(frame), elapsed


def run_lammps(folder, state, case, settings, lmp, potential, ensemble, steps=None):
    folder.mkdir(parents=True, exist_ok=False)
    # State masses use eV ps^2/A^2; metal data files require atomic mass units.
    write_data(folder/"system.data", replace(state, masses=(63.55,)*len(state.ids)), {})
    dt = settings["dt_ps"]
    parameters = settings[ensemble.lower()]
    steps = round(parameters["duration_ps"]/dt) if steps is None else steps
    if ensemble == "NPT":
        bath = (f"fix bath all npt temp {case['target']} {case['target']} .1 iso 0 0 1 "
                "tchain 3 pchain 3 mtk yes fixedpoint 0 0 0")
        fixes = [bath, "fix_modify bath temp full press tensor"]
    else:
        fixes = ["fix move all nve", f"fix bath all langevin {case['target']} {case['target']} .1 {case['seed']+900000}"]
    columns = "step pe ke etotal c_completed_temp c_completed_pressure vol lx ly lz c_completed_pressure[1] c_completed_pressure[2] c_completed_pressure[3] c_completed_pressure[4] c_completed_pressure[5] c_completed_pressure[6] c_velocity_sum[1] c_velocity_sum[2] c_velocity_sum[3]"
    commands = ["units metal", "atom_style full", "boundary p p p", "atom_modify sort 0 0", "read_data system.data",
                "pair_style eam", f'pair_coeff * * "{potential}"', "neighbor .3 bin", "neigh_modify every 1 delay 0 check yes",
                "compute full all temp", "compute_modify full extra/dof 0", "compute tensor all pressure full", *fixes,
                "compute completed_temp all temp", "compute_modify completed_temp extra/dof 0",
                "compute completed_pressure all pressure completed_temp", "compute velocity_sum all reduce sum vx vy vz", f"timestep {dt}",
                "thermo_style custom "+columns, "thermo_modify norm no format float %.17g", f"thermo {round(settings['observation_ps']/dt)}",
                f"run {steps}"]
    (folder/"in.run").write_text("\n".join(commands)+"\n", encoding="ascii")
    start = time.perf_counter()
    run = subprocess.run([str(lmp), "-in", "in.run", "-log", "none"], cwd=folder, capture_output=True, text=True)
    (folder/"screen.txt").write_text(run.stdout+run.stderr)
    if run.returncode:
        raise RuntimeError(run.stdout[-4000:]+run.stderr)
    rows = []
    for line in run.stdout.splitlines():
        fields = line.split()
        if len(fields) == 19 and fields[0].isdigit():
            values = list(map(float, fields)); step, pe, ke, total, temperature, pressure, volume, lx, ly, lz = values[:10]
            tensor, velocity_sum = values[10:16], np.array(values[16:19])
            com = .5*63.55*AMU_TO_EV_PS2_PER_A2*float(velocity_sum@velocity_sum)/len(state.ids)
            rows.append((int(step), pe, ke, total, temperature, pressure/LAMMPS_PRESSURE*GPA,
                         (lx*ly*lz)**(1/3)/case["side"], volume, *(np.array(tensor)/LAMMPS_PRESSURE*GPA), com/ke if ke else 0.))
    expected = steps//round(settings["observation_ps"]/dt)+1
    if len(rows) != expected:
        raise ValueError("source observation count differs from design")
    with gzip.open(folder/"energies.csv.gz", "wt", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream, lineterminator="\n"); writer.writerow(FIELDS); writer.writerows(rows)
    return time.perf_counter()-start


def short_control(folder, state, model, case, settings, lmp, potential):
    folder.mkdir(parents=True)
    control = npt_control(case, settings)
    fixes = ["unfix integrate", f"fix bath all npt temp {case['target']} {case['target']} .1 iso 0 0 1 tchain 3 pchain 3 fixedpoint 0 0 0",
             "fix_modify bath temp full press tensor"]
    source, atoms, boxes = reference(folder, str(lmp), replace(state, masses=(63.55,)*len(state.ids)), {},
        ["pair_style eam", f'pair_coeff * * "{potential}"'], settings["dt_ps"], settings["short_source_control"]["steps"],
        fixes=fixes, units="metal", record_boxes=True, independent_thermo=True)
    errors = np.zeros(7)
    for frame, thermo, coordinates, box in zip(periodic_md(state.positions, state.velocities, state.cell,
        masses=state.masses, potentials=(model,), dt=settings["dt_ps"], steps=len(source)-1, npt=control, pressure=True), source, atoms, boxes):
        errors = np.maximum(errors, (np.max(abs(frame.positions-coordinates[:, 1:4])), np.max(abs(frame.velocities-coordinates[:, 4:7])),
            np.max(abs(frame.forces-coordinates[:, 7:10])), np.max(abs(frame.settings.box-box)), abs(frame.potential_energy-thermo[1]),
            abs(frame.kinetic_energy-thermo[2]), np.max(abs(np.array(frame.pressure_tensor)-thermo[5:11]/LAMMPS_PRESSURE))))
    result = dict(case=case, fields=settings["short_source_control"]["fields"], errors=errors.tolist(),
                  passed=bool(max(errors) <= settings["short_source_control"]["maximum_absolute_error"]))
    write_json(folder/"comparison.json", result)
    if not result["passed"]:
        raise ValueError("short deterministic source comparison failed: "+str(result))
    return result


def complete(folder, case, **extra):
    result = dict(case, status="completed", **extra, sha256={str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "complete.json"})
    write_json(folder/"complete.json", result)
    return result


def recovered(folder):
    receipt = folder/"complete.json"
    if not receipt.exists():
        return None
    result = json.loads(receipt.read_text())
    for name, expected in result["sha256"].items():
        if digest(folder/name) != expected:
            raise ValueError("saved case digest differs: "+str(folder/name))
    return result


def npt_job(out, settings, case, lmp, potential, pilot=False):
    folder = Path(out)/"raw"/case["name"]
    if recovered(folder):
        return recovered(folder)
    folder.mkdir(parents=True, exist_ok=False)
    model = EAM.from_funcfl(potential, element="Cu"); state = initial(case, settings)
    write_json(folder/"initial.json", dict(positions=state.positions, velocities=state.velocities, cell=state.cell.lengths,
                                          masses=state.masses, types=state.types))
    control = short_control(folder/"source-control", state, model, case, settings, lmp, potential)
    native_end, elapsed = run_native(folder, state, model, case, settings, "NPT", coordinates=case["replica"] == 0,
                                    steps=1000 if pilot else None)
    source_elapsed = run_lammps(folder/"lammps", state, case, settings, lmp, potential, "NPT", steps=1000 if pilot else None)
    with gzip.open(folder/"energies.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    retained = [float(row["lattice"]) for row in rows if settings["npt"]["discard_ps"] <= int(row["step"])*settings["dt_ps"] < settings["npt"]["duration_ps"]]
    mean_lattice = float(np.mean(retained)) if retained else float(rows[-1]["lattice"])
    np.savez_compressed(folder/"branch-state.npz", positions=native_end.positions, velocities=native_end.velocities,
                        lengths=native_end.cell.lengths, mean_lattice=mean_lattice)
    return complete(folder, case, source_control=control, mean_lattice_A=mean_lattice,
                    native_seconds=elapsed, source_seconds=source_elapsed, pilot=pilot)


def strain_state(root, case, mode, amount):
    with np.load(root/"branch-state.npz") as saved:
        length = float(saved["mean_lattice"])*case["side"]
        positions = saved["positions"]*(length/saved["lengths"])
        velocities = saved["velocities"].copy()
    deformation = np.eye(3)
    if mode == "isotropic":
        deformation *= 1+amount
    elif mode == "uniaxial_x":
        deformation[0, 0] += amount
    elif mode == "simple_xy_shear":
        deformation[0, 1] += amount
    else:
        raise ValueError("unknown deformation")
    cell = Cell(tuple(length*np.diag(deformation)), (length*deformation[0, 1], 0., 0.))
    n = len(positions)
    return State(tuple(range(n)), (63.55*AMU_TO_EV_PS2_PER_A2,)*n, positions@deformation.T, velocities, cell, types=(1,)*n)


def branches(settings):
    result = []
    for case in cases(settings):
        amplitudes = [settings["nvt"]["strain"]]
        secondary = settings["secondary_strain"]
        if case["side"] == secondary["supercell"] and case["replica"] == secondary["replica"]:
            amplitudes.append(secondary["strain"])
        for amplitude in amplitudes:
            for mode in settings["nvt"]["modes"]:
                for sign in settings["nvt"]["signs"]:
                    result.append(dict(case, root_name=case["name"], name=f"{case['name']}-{mode}-{sign*amplitude:+g}",
                                       mode=mode, amount=sign*amplitude))
    return result


def nvt_job(out, settings, case, lmp, potential, pilot=False):
    folder = Path(out)/"raw"/case["name"]
    if recovered(folder):
        return recovered(folder)
    folder.mkdir(parents=True, exist_ok=False)
    parent = Path(out)/"raw"/case["root_name"]
    source = recovered(parent)
    if source is None or source.get("pilot"):
        raise ValueError("production NVT needs a verified completed production NPT parent")
    state = strain_state(parent, case, case["mode"], case["amount"])
    model = EAM.from_funcfl(potential, element="Cu")
    _, elapsed = run_native(folder, state, model, case, settings, "NVT")
    source_elapsed = run_lammps(folder/"lammps", state, case, settings, lmp, potential, "NVT")
    return complete(folder, case, parent_sha256=digest(parent/"complete.json"), native_seconds=elapsed, source_seconds=source_elapsed)


def collect(kind, out, workers, lmp, potential, resume=False):
    settings = json.loads(PROTOCOL.read_text())
    for path in (PROTOCOL, Path(__file__), ROOT/"benchmarks/copper_elasticity.py", ROOT/"benchmarks/native_physics.py"):
        name = str(path.resolve().relative_to(ROOT))
        if subprocess.check_output(["git", "show", "HEAD:"+name], cwd=ROOT) != path.read_bytes():
            raise ValueError("commit the collection protocol, program and helpers before collection")
    if digest(potential) != settings["potential_sha256"]:
        raise ValueError("potential differs from frozen design")
    pilot = kind == "pilot"
    if not out.exists():
        out.mkdir(parents=True)
        runtime = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT/"matterweave").glob("*.py"))}
        write_json(out/"environment.json", dict(settings=settings, environment=provenance(), program_sha256=digest(__file__),
            protocol_sha256=digest(PROTOCOL), potential_sha256=digest(potential), lammps_sha256=digest(lmp), runtime_sha256=runtime,
            lammps_version=subprocess.check_output([str(lmp), "-h"], text=True).splitlines()[1], pilot=pilot))
    elif not resume:
        raise ValueError("use a fresh output directory or explicitly resume a verified collection")
    env = json.loads((out/"environment.json").read_text())
    if env["program_sha256"] != digest(__file__) or env["protocol_sha256"] != digest(PROTOCOL) or env["lammps_sha256"] != digest(lmp) or env["pilot"] != pilot:
        raise ValueError("collection definitions changed")
    selection = cases(settings) if kind != "nvt" else branches(settings)
    if pilot:
        selection = [dict(row, seed=row["seed"]+7000000, name="pilot-"+row["name"]) for row in selection if row["replica"] == 0 and row["target"] == 600]
    job = nvt_job if kind == "nvt" else npt_job
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, str(out), settings, case, str(lmp), str(potential), pilot): case for case in selection}
        for future in as_completed(futures):
            case = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(case, status="failed", error=str(exc)); write_json(out/(case["name"]+"-failure.json"), result)
            results.append(result)
            print(json.dumps(dict(name=case["name"], status=result["status"], error=result.get("error"))), flush=True)
    report = dict(kind=kind, planned=len(selection), failed=sum(row["status"] != "completed" for row in results), cases=results)
    write_json(out/(kind+"-collection.json"), report)
    if report["failed"]:
        raise RuntimeError("collection failures retained: "+str(report["failed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pilot", "npt", "nvt"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lmp", required=True, type=Path)
    parser.add_argument("--potential", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    collect(args.kind, args.out.resolve(), args.workers, args.lmp.resolve(), args.potential.resolve(), args.resume)


if __name__ == "__main__":
    main()
