#!/usr/bin/env python3
"""Curate measured follow-up data and desktop views without rerunning dynamics."""

import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.copper_elasticity import EAM, GPA, native, state_for
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import ROOT, digest, write_json


def compress(source, destination):
    with Path(source).open("rb") as stream, Path(destination).open("xb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as zipped:
            shutil.copyfileobj(stream, zipped)


def copper_views(source, out, potential):
    from matterweave.trajectory import write_dump_frame
    report = json.loads((source/"results.json").read_text())
    if digest(potential) != json.loads((source/"environment.json").read_text())["potential_sha256"]:
        raise ValueError("copper potential changed before view generation")
    model = EAM.from_funcfl(potential, element="Cu")
    records = []
    for particles, side in ((108, 3), (256, 4)):
        folder = out/"raw"/f"fcc-{particles}"
        folder.mkdir(parents=True)
        rows = [row for row in report["cases"] if row["particles"] == particles]
        with (folder/"energies.csv").open("w", newline="") as stream, (folder/"trajectory.dump").open("w") as dump:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("step", "potential", "kinetic", "total", "temperature", "pressure"))
            for index, row in enumerate(rows):
                state = replace(state_for(side, row["lattice_A"], row["strain"], row["amount"], row["jitter"]), step=index)
                evaluation, pressure = native(state, model)
                if abs(evaluation.energy-row["energy_eV"])/particles > 1e-10:
                    raise ValueError("static view re-evaluation differs from collected energy")
                energy = row["energy_eV"]/particles
                writer.writerow((index, energy, 0., energy, 0., np.mean(pressure[:3])*GPA))
                write_dump_frame(dump, state, evaluation.forces, state.cell.lengths)
        compress(folder/"energies.csv", folder/"energies.csv.gz")
        compress(folder/"trajectory.dump", folder/"trajectory.dump.gz")
        (folder/"energies.csv").unlink()
        (folder/"trajectory.dump").unlink()
        write_json(folder/"run.json", dict(status="completed", dt=None,
            units=dict(temperature="K", pressure="GPa", total="eV/atom", potential="eV/atom"),
            video_title="Static FCC copper configuration sequence (not molecular-dynamics time)",
            observables=dict(total="Energy per atom", potential="Potential per atom", temperature="Static temperature"),
            note="Static copper configurations: step numbers are configuration indices, not molecular-dynamics time. Energies and stresses are native measurements; coordinates and forces re-evaluate the same prescribed states."))
        modulus = next(row["native"]["stress_GPa"]["B"] for row in report["elastic"] if row["particles"] == particles and row["amplitude"] == .0001)
        records.append(dict(name=f"fcc-copper-{particles}", family="material", status="completed", particles=particles,
            result_directory=f"raw/fcc-{particles}", primary_metric=dict(label="Bulk modulus", value=modulus, unit="GPa")))
    write_json(out/"summary.json", dict(protocol_sha256=report["protocol_sha256"], cases=records, count=2, failed=0,
        limitations="Static FCC copper under one fitted EAM model. Configuration indices are not elapsed time. Experimental comparisons retain temperature and calibration limitations."))


def bridge_views(out):
    report = json.loads((out/"analysis.json").read_text())
    settings = report["settings"]
    window = settings["activations"].index(.3)
    selected = {i: [] for i in range(settings["replicas"])}
    with gzip.open(out/"samples.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["window"]) == window:
                selected[int(row["replica"])].append(row)
    records = []
    schedule = "fifteen" if "fifteen" in report["summary"] else "eleven"
    for replica, rows in selected.items():
        folder = out/"raw"/f"replica-{replica}-lambda0.3"
        folder.mkdir(parents=True)
        with (folder/"energies.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("step", "potential", "kinetic", "total", "temperature", "pressure"))
            for row in rows:
                potential, kinetic = float(row["energy_"+str(window)]), float(row["kinetic"])
                writer.writerow((row["step"], potential, kinetic, potential+kinetic, 2*kinetic/(3*settings["particles"]), row["pressure"]))
        compress(folder/"energies.csv", folder/"energies.csv.gz")
        (folder/"energies.csv").unlink()
        write_json(folder/"run.json", dict(status="completed", dt=settings["timesteps"][0], units="reduced",
            note="This view shows lambda=0.3 trajectory measurements. The table's MBAR endpoint uses the entire multistate data set and is not an instantaneous trajectory observable. Coordinates were not retained for this collection."))
        case = report["replicas"][replica]["schedules"][schedule]
        value = case["reference"]["mbar_per_particle"] if case["status"] == "completed" else None
        records.append(dict(name=f"bridge-{schedule}-replica-{replica}", replica=replica, family="free_energy", status=case["status"],
            result_directory=f"raw/replica-{replica}-lambda0.3", dt=settings["timesteps"][0], activation=.3,
            primary_metric=dict(label="MBAR F_ex/N", value=value, unit="reduced"),
            analysis_window=dict(discard_step=4000, end_step=20001, block_steps=2000)))
    write_json(out/"summary.json", dict(protocol_sha256=report["protocol_sha256"], cases=records, count=len(records),
        failed=sum(r["status"] != "completed" for r in records),
        limitations="Four independent replicas. Opened curves show lambda=0.3 scalar sampling observations; the free-energy endpoint combines all windows. Solver agreement is separate from sampling accuracy."))


def publish(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    current = provenance()
    sources = dict(thermal=args.thermal, bridge_eleven=args.bridge, bridge_fifteen=args.refinement,
                   copper=args.copper, continuation=args.continuation)
    protocols = dict(thermal="followup-protocol.json", bridge_eleven="followup-protocol.json",
                     bridge_fifteen="bridge-refinement-protocol.json", copper="copper-protocol.json",
                     continuation="thermal-continuation-protocol.json")
    for name, source in sources.items():
        source = source.resolve()
        target = out/name
        target.mkdir()
        environment = json.loads((source/"environment.json").read_text())
        if environment["environment"]["module_sha256"] != current["module_sha256"]:
            raise ValueError("runtime differs from the measured collection: "+name)
        if digest((ROOT/'benchmarks/protocols')/protocols[name]) != environment["protocol_sha256"]:
            raise ValueError("committed protocol differs from the collection: "+name)
        for filename in ("environment.json", "protocol.json", "analysis.json", "results.json", "collection.json", "replay.json",
                         "equilibrium-probes.json", "equation-of-state.csv", "summary.json"):
            if (source/filename).exists():
                shutil.copyfile(source/filename, target/filename)
        shutil.copyfile((ROOT/'benchmarks/protocols')/protocols[name], target/"protocol.json")
        if name.startswith("bridge"):
            for filename in ("samples.csv", "structure.csv"):
                compress(source/filename, target/(filename+".gz"))
            write_json(target/"published.json", dict(samples_sha256=digest(source/"samples.csv"),
                structure_sha256=digest(source/"structure.csv"), note="Compressed complete merged observations. Unpack in a disposable copy before reanalysis; source replica receipts were verified before publication."))
            bridge_views(target)
        elif name in ("thermal", "continuation"):
            report = json.loads((source/"summary.json").read_text())
            for record in report["cases"]:
                if record["status"] != "completed":
                    continue
                origin, destination = source/record["result_directory"], target/record["result_directory"]
                destination.mkdir(parents=True)
                expected = record.get("sha256", record.get("output_sha256", {}))
                if digest(origin/"energies.csv") != expected["energies.csv"]:
                    raise ValueError("source observations changed")
                compress(origin/"energies.csv", destination/"energies.csv.gz")
                shutil.copyfile(origin/"run.json", destination/"run.json")
            write_json(target/"published.json", dict(note="Complete scalar observations, compressed without changing their bytes. Particle coordinates are retained for selected video cases. Original source receipts remain in analysis/summary records; reanalysis verifies every scalar-observation hash."))
        elif name == "copper":
            copper_views(source, target, args.potential.resolve())
    selected = [("thermal", "lj-dt0.001-from0.2-r0"), ("continuation", "temperature-r0-from0.2-to1.6")]
    if args.with_media:
        from matterweave_gui.media import export_movie, render_frame
        from matterweave_gui.trajectory import Trajectory
        for name, case in selected:
            origin = sources[name].resolve()/"raw"/case
            destination = out/name/"raw"/case
            record = next(row for row in json.loads((out/name/"summary.json").read_text())["cases"] if row["name"] == case)
            expected = record.get("sha256", record.get("output_sha256"))
            if digest(origin/"trajectory.dump") != expected["trajectory.dump"]:
                raise ValueError("video source coordinates changed")
            compress(origin/"trajectory.dump", destination/"trajectory.dump.gz")
            for filename in ("input.json", "checkpoint.npz"):
                if (origin/filename).exists():
                    shutil.copyfile(origin/filename, destination/filename)
            dt = json.loads((origin/"run.json").read_text())["dt"]
            movie = out/name/(case+".mp4")
            export_movie(destination/"trajectory.dump.gz", movie, fps=12, dt=dt, title=case+" | recorded coordinates")
            render_frame(Trajectory(destination/"trajectory.dump.gz")[-1], dt=dt, title=case).save(movie.with_suffix(".png"))
    receipt = dict(program_sha256=digest(__file__), runtime_sha256=current["module_sha256"],
        artifacts={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
        note="Published observations and source-specific limitations are preserved. Replay is not independent sampling; static copper views are not dynamics.")
    write_json(out/"evidence.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("thermal", "bridge", "refinement", "copper", "continuation", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--potential", type=Path, default=lammps_potentials()/"Cu_u3.eam")
    parser.add_argument("--with-media", action="store_true")
    publish(parser.parse_args())


if __name__ == "__main__":
    main()
