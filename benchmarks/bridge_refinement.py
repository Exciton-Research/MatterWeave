#!/usr/bin/env python3
"""Replay common trajectories exactly while collecting added bridge windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess

from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import ROOT, bridge_job, digest, write_json

PROTOCOL = ROOT/"benchmarks/protocols/bridge-refinement-protocol.json"


def verify_replay(source, out, old_grid, new_grid):
    def load(path, grid, kind):
        keys = ("replica", "window", "step") if kind == "samples" else ("replica", "window", "radius_lower")
        with path.open() as stream:
            return {(row[keys[0]], grid[int(row[keys[1]])], row[keys[2]]): row for row in csv.DictReader(stream)}
    checked = 0
    for kind in ("samples", "structure"):
        old, new = load(source/(kind+".csv"), old_grid, kind), load(out/(kind+".csv"), new_grid, kind)
        for key, row in old.items():
            other = new[key]
            fields = ("kinetic", "pressure", "structure", "coordination") if kind == "samples" else ("pairs", "observations", "g")
            for field in fields:
                if row[field] != other[field]:
                    raise ValueError(f"retained {field} changed at {key}")
                checked += 1
            if kind == "samples":
                for index, activation in enumerate(old_grid):
                    if row["energy_"+str(index)] != other["energy_"+str(new_grid.index(activation))]:
                        raise ValueError("retained cross-state energy changed")
                    checked += 1
    return dict(passed=True, retained_values_compared=checked,
                source_samples_sha256=digest(source/"samples.csv"), expanded_samples_sha256=digest(out/"samples.csv"))


def collect(source, out, workers):
    plan = json.loads(PROTOCOL.read_text())
    if digest(source/"analysis.json") != plan["source_analysis_sha256"]:
        raise ValueError("prior bridge analysis differs from the fixed refinement design")
    for path in (PROTOCOL, Path(__file__)):
        name = str(path.resolve().relative_to(ROOT))
        if subprocess.check_output(["git", "show", "HEAD:"+name], cwd=ROOT) != path.read_bytes():
            raise ValueError("commit the refinement design and driver before collection")
    old = json.loads((source/"environment.json").read_text())
    current = provenance()
    for name in ("module_sha256", "python", "numpy"):
        if current[name] != old["environment"][name]:
            raise ValueError("replay numerical environment differs: "+name)
    if digest(ROOT/"benchmarks/fluid_free_energy.py") != old["related_source_sha256"]["fluid_free_energy.py"]:
        raise ValueError("trajectory collector differs from the original")
    settings = dict(old["settings"])
    settings.update(retained_eleven=settings["activations"], activations=plan["activations"],
                    window_seed_offsets=plan["window_seed_offsets"], fixed_common_strides=plan["fixed_common_strides"])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"environment.json", dict(settings=settings, environment=current, protocol_sha256=digest(PROTOCOL),
               program_sha256=digest(__file__), source_analysis_sha256=digest(source/"analysis.json"),
               interpretation=plan["design_timing"]))
    write_json(out/"protocol.json", plan)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(bridge_job, out, settings, replica): replica for replica in range(settings["replicas"])}
        for future in as_completed(jobs):
            try:
                record = future.result()
            except Exception as exc:
                record = dict(replica=jobs[future], status="failed", error=str(exc))
            records.append(record)
    failed = sum(row["status"] != "completed" for row in records)
    write_json(out/"collection.json", dict(cases=records, failed=failed))
    if failed:
        raise SystemExit(1)
    for name in ("samples.csv", "structure.csv"):
        with (out/name).open("w", newline="") as destination:
            writer = None
            for replica in range(settings["replicas"]):
                with (out/"replicas"/str(replica)/name).open() as stream:
                    reader = csv.DictReader(stream)
                    if writer is None:
                        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames, lineterminator="\n")
                        writer.writeheader()
                    writer.writerows(reader)
    write_json(out/"replay.json", verify_replay(source, out, old["settings"]["activations"], settings["activations"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    collect(args.source.resolve(), args.out.resolve(), args.workers)


if __name__ == "__main__":
    main()
