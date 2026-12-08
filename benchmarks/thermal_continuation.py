#!/usr/bin/env python3
"""Extend the exact original offset-producing checkpoints without changing phase."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

from benchmarks.followup_analysis import replica_interval
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import ROOT, digest, write_json

PROTOCOL = ROOT/"benchmarks/protocols/thermal-continuation-protocol.json"


def collect(source, out):
    from matterweave.checkpoint import restart, save_checkpoint
    from matterweave.trajectory import write_dump_frame
    plan = json.loads(PROTOCOL.read_text())
    for path in (PROTOCOL, Path(__file__)):
        name = str(path.resolve().relative_to(ROOT))
        if subprocess.check_output(["git", "show", "HEAD:"+name], cwd=ROOT) != path.read_bytes():
            raise ValueError("commit the diagnostic protocol and program before continuing")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"environment.json", dict(protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__), environment=provenance()))
    results = []
    dt = plan["dt"]
    for case in plan["sources"]:
        origin = source/"raw"/case["name"]
        if digest(origin/"checkpoint.npz") != case["checkpoint_sha256"]:
            raise ValueError("original checkpoint changed")
        folder = out/"raw"/case["name"]
        folder.mkdir(parents=True)
        original = json.loads((origin/"input.json").read_text())
        original["steps"] = plan["saved_step"]+plan["additional_steps"]
        write_json(folder/"input.json", original)
        prior_means, late, blocks = [], [], [[] for _ in range(8)]
        with (origin/"energies.csv").open() as stream:
            prior = list(csv.DictReader(stream))
        early_mean = sum(float(row["temperature"]) for row in prior if 5 <= int(row["step"])*dt <= 20)/sum(5 <= int(row["step"])*dt <= 20 for row in prior)
        fields = list(prior[0])
        shutil.copyfile(origin/"trajectory.dump", folder/"trajectory.dump")
        with (folder/"energies.csv").open("w", newline="") as log, (folder/"trajectory.dump").open("a") as dump:
            writer = csv.DictWriter(log, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in prior if int(row["step"]) < plan["saved_step"] and int(row["step"]) % 10 == 0)
            for frame in restart(origin/"checkpoint.npz", steps=plan["additional_steps"], pressure=True):
                if frame.step == plan["saved_step"]:
                    if frame.step != int(prior[-1]["step"]):
                        raise ValueError("saved step differs from original measurements")
                if frame.step % 10 == 0:
                    temperature = 2*frame.kinetic_energy/(3*len(frame.positions))
                    row = dict(step=frame.step, potential=frame.potential_energy, kinetic=frame.kinetic_energy,
                               total=frame.potential_energy+frame.kinetic_energy, temperature=temperature,
                               pressure=frame.pressure_tensor.scalar)
                    row.update(zip(("pxx","pyy","pzz","pxy","pxz","pyz"), frame.pressure_tensor))
                    writer.writerow(row)
                    if frame.step < original["steps"]:
                        late.append(temperature)
                        blocks[(frame.step-plan["saved_step"])//5000].append(temperature)
                if frame.step > plan["saved_step"] and frame.step % 250 == 0:
                    write_dump_frame(dump, frame, frame.forces, frame.settings.box)
            save_checkpoint(folder/"checkpoint.npz", frame)
        if frame.step != original["steps"]:
            raise ValueError("continuation stopped before its planned endpoint")
        window = dict(discard_step=10000, end_step=50000, block_steps=5000)
        write_json(folder/"run.json", dict(status="completed", dt=dt, units="reduced", trajectory="trajectory.dump",
                   continued_from_sha256=case["checkpoint_sha256"], analysis_window=window))
        result = dict(name=case["name"], replica=case["replica"], family="temperature", target=1.6,
                      model="lj", dt=dt, initial_temperature=.2, particles=108, status="completed", result_directory="raw/"+case["name"],
                      original_early_mean=early_mean, continued_late_mean=sum(late)/len(late),
                      block_means=[sum(values)/len(values) for values in blocks], analysis_window=window,
                      metrics=dict(mean_temperature=sum(late)/len(late)),
                      output_sha256={p.name:digest(p) for p in sorted(folder.iterdir())})
        results.append(result)
        print(json.dumps(dict(replica=case["replica"], original=early_mean, continued=result["continued_late_mean"])), flush=True)
    write_json(out/"summary.json", dict(protocol_sha256=digest(PROTOCOL), cases=results, count=3, failed=0,
        original_interval=replica_interval(r["original_early_mean"] for r in results),
        continued_interval=replica_interval(r["continued_late_mean"] for r in results),
        limitations="Three originally selected replicas, conditional diagnostic. Preserved physical phase; descriptive Student intervals do not certify equilibration or coverage."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.source.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
