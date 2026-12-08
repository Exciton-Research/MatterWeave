#!/usr/bin/env python3
"""Collect the committed thermal and overlap-bridge follow-up designs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from benchmarks.reference_throughput import provenance

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"benchmarks/protocols/followup-protocol.json"


def digest(path):
    from benchmarks.research_paths import recorded_path
    return hashlib.sha256(recorded_path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n", encoding="ascii")


def thermal_cases(settings):
    return [dict(model=model, dt=dt, initial_temperature=initial, replica=replica,
                 name=f"{model}-dt{dt}-from{initial}-r{replica}")
            for model in settings["models"] for dt in settings["timesteps"]
            for initial in settings["initial_temperatures"] for replica in range(settings["replicas"])]


def thermal_job(out, settings, case):
    import numpy as np
    from matterweave import Langevin, LennardJones
    from matterweave.array_md import periodic_md
    from matterweave.native import split_potentials
    from matterweave.trajectory import write_dump_frame
    folder = Path(out)/"raw"/case["name"]
    folder.mkdir(parents=True, exist_ok=False)
    n = settings["particles"]
    length = (n/settings["density"])**(1/3)
    basis = np.array(((0., 0., 0.), (0., .5, .5), (.5, 0., .5), (.5, .5, 0.)))
    positions = np.array([b+cell for cell in np.ndindex((3,)*3) for b in basis])*length/3
    seed = settings["seed_base"]+case["replica"]
    velocity = np.random.default_rng(seed).normal(size=(n, 3))
    velocity -= velocity.mean(axis=0)
    velocity *= np.sqrt(3*n*case["initial_temperature"]/np.sum(velocity**2))
    dt = case["dt"]
    stream_offset = 10000*settings["models"].index(case["model"])+1000*settings["timesteps"].index(dt)
    bath = Langevin(settings["temperature"], .5, seed+settings["bath_seed_offset"]+stream_offset)
    models = [LennardJones(cutoff_mode="force_shift", skin=.3)] if case["model"] == "lj" else []
    total = round(settings["duration"]/dt)
    observe, record = round(settings["observation_interval"]/dt), round(settings["trajectory_interval"]/dt)
    source = dict(version=1, positions=positions.tolist(), velocities=velocity.tolist(), box=[length]*3,
                  dt=dt, steps=total, potentials={"lennard_jones": dict(cutoff=2.5, cutoff_mode="force_shift", skin=.3)} if models else {},
                  thermostat=dict(style="langevin", temperature=bath.temperature, damp=bath.damp, seed=bath.seed))
    write_json(folder/"input.json", source)
    write_json(folder/"run.json", dict(status="running", dt=dt, trajectory="trajectory.dump", units="reduced",
                                     observation_interval=settings["observation_interval"], case=case))
    with (folder/"energies.csv").open("w", newline="") as log, (folder/"trajectory.dump").open("w") as dump:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("step", "potential", "kinetic", "total", "temperature", "pressure"))
        frames = periodic_md(positions, velocity, (length,)*3, **split_potentials(models), dt=dt,
                             steps=total, thermostat=bath, pressure=True)
        for frame in frames:
            if frame.step % observe == 0 or frame.step == total:
                writer.writerow((frame.step, frame.potential_energy, frame.kinetic_energy,
                                 frame.potential_energy+frame.kinetic_energy, 2*frame.kinetic_energy/(3*n),
                                 frame.pressure_tensor.scalar))
            if frame.step % record == 0 or frame.step == total:
                write_dump_frame(dump, frame, frame.forces, (length,)*3)
    write_json(folder/"run.json", dict(status="completed", dt=dt, trajectory="trajectory.dump", units="reduced",
                                     observation_interval=settings["observation_interval"], case=case))
    result = dict(case, status="completed", result_directory="raw/"+case["name"],
                  sha256={p.name: digest(p) for p in sorted(folder.iterdir())})
    write_json(folder/"complete.json", result)
    return result


def bridge_job(out, settings, replica):
    from benchmarks.fluid_free_energy import sample
    folder = Path(out)/"replicas"/str(replica)
    folder.mkdir(parents=True, exist_ok=False)
    local = dict(settings, replica_indices=[replica])
    controls = sample(local, folder)
    record = dict(replica=replica, status="completed", controls=controls,
                  samples_sha256=digest(folder/"samples.csv"), structure_sha256=digest(folder/"structure.csv"))
    write_json(folder/"complete.json", record)
    return record


def collect(kind, out, workers):
    for path in (PROTOCOL, Path(__file__)):
        relative = str(path.resolve().relative_to(ROOT))
        if subprocess.check_output(["git", "show", "HEAD:"+relative], cwd=ROOT) != path.read_bytes():
            raise ValueError("commit the protocol and collector before collection")
    settings = json.loads(PROTOCOL.read_text())[kind]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"environment.json", dict(settings=settings, environment=provenance(),
               protocol_sha256=digest(PROTOCOL), collector_sha256=digest(__file__),
               protocol_commit=subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(PROTOCOL)], cwd=ROOT, text=True).strip(),
               related_source_sha256={name: digest(ROOT/"benchmarks"/name) for name in ("fluid_free_energy.py", "research_followup.py")}))
    write_json(out/"protocol.json", json.loads(PROTOCOL.read_text()))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if kind == "thermal":
            jobs = {pool.submit(thermal_job, out, settings, case): case["name"] for case in thermal_cases(settings)}
        else:
            jobs = {pool.submit(bridge_job, out, settings, replica): str(replica) for replica in range(settings["replicas"])}
        for future in as_completed(jobs):
            try:
                result = future.result()
            except Exception as exc:
                result = dict(name=jobs[future], status="failed", error=str(exc))
            results.append(result)
            print(json.dumps(dict(case=jobs[future], status=result["status"])), flush=True)
    write_json(out/"collection.json", dict(kind=kind, cases=results, failed=sum(r["status"] != "completed" for r in results)))
    if kind == "bridge" and all(r["status"] == "completed" for r in results):
        for name in ("samples.csv", "structure.csv"):
            with (out/name).open("w", newline="") as stream:
                writer = None
                for replica in range(settings["replicas"]):
                    with (out/"replicas"/str(replica)/name).open() as source:
                        rows = csv.DictReader(source)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=rows.fieldnames, lineterminator="\n")
                            writer.writeheader()
                        writer.writerows(rows)
    if any(r["status"] != "completed" for r in results):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("thermal", "bridge"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    collect(args.kind, args.out.resolve(), args.workers)


if __name__ == "__main__":
    main()
