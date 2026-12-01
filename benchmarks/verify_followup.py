#!/usr/bin/env python3
"""Verify curated data, replay receipts and movies without hiding failed estimates."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

from benchmarks.research_followup import digest, write_json


def expanded_digest(path):
    result = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(folder):
    evidence = json.loads((folder/"evidence.json").read_text())
    for name, expected in evidence["artifacts"].items():
        if digest(folder/name) != expected:
            raise ValueError("artifact digest differs: "+name)
    scalar_cases = 0
    for group in ("thermal", "continuation"):
        summary = json.loads((folder/group/"summary.json").read_text())
        for case in summary["cases"]:
            if case["status"] != "completed":
                continue
            path = folder/group/case["result_directory"]/"energies.csv.gz"
            expected = case.get("sha256", case.get("output_sha256"))["energies.csv"]
            if expanded_digest(path) != expected:
                raise ValueError("decompressed scalar observations differ")
            with gzip.open(path, "rt", newline="") as stream:
                rows = list(csv.DictReader(stream))
            end = round(100/case["dt"])
            if int(rows[-1]["step"]) != end:
                raise ValueError("scalar series lacks its planned endpoint")
            scalar_cases += 1
    for group in ("bridge_eleven", "bridge_fifteen"):
        report = json.loads((folder/group/"analysis.json").read_text())
        for name in ("samples", "structure"):
            if expanded_digest(folder/group/(name+".csv.gz")) != report[name+"_sha256"]:
                raise ValueError("decompressed bridge observations differ")
    replay = json.loads((folder/"bridge_fifteen/replay.json").read_text())
    if not replay["passed"]:
        raise ValueError("retained replay did not preserve original observations")
    copper = json.loads((folder/"copper/results.json").read_text())
    if not copper["passed"] or len(copper["cases"]) != 94:
        raise ValueError("copper source/derivative controls did not all pass")
    movies = {}
    if list(folder.rglob("*.mp4")):
        import imageio_ffmpeg
        import numpy as np
        from matterweave_gui.trajectory import Trajectory
        for path in sorted(folder.rglob("*.mp4")):
            receipt = json.loads(path.with_suffix(".mp4.json").read_text())
            source = path.parent/"raw"/path.stem
            trajectory = source/"trajectory.dump.gz"
            if digest(trajectory) != receipt["trajectory_sha256"]:
                raise ValueError("movie source digest differs")
            frames = Trajectory(trajectory)
            if [frames.steps[i] for i in receipt["frame_indices"]] != receipt["steps"]:
                raise ValueError("movie does not identify the correct recorded steps")
            count, duration = imageio_ffmpeg.count_frames_and_secs(str(path))
            if count != len(receipt["steps"]) or abs(duration-count/receipt["fps"]) > .02:
                raise ValueError("decoded movie length differs")
            if (source/"checkpoint.npz").exists():
                with np.load(source/"checkpoint.npz", allow_pickle=False) as checkpoint:
                    if not np.array_equal(np.array(frames[-1].positions), checkpoint["positions"]):
                        raise ValueError("final recorded coordinates differ from checkpoint")
            movies[str(path.relative_to(folder))] = dict(decoded_frames=count, seconds=duration, final_step=frames.steps[-1])
    refinement = json.loads((folder/"bridge_fifteen/analysis.json").read_text())
    return dict(passed=True, artifacts=len(evidence["artifacts"]), complete_scalar_cases=scalar_cases,
                copper_matched_cases=94, replayed_values=replay["retained_values_compared"], movies=movies,
                fifteen_state_solver_matches=refinement["summary"]["fifteen"]["independent_matches"],
                seven_state_solver_matches=refinement["summary"]["seven"]["independent_matches"],
                overlap_diagnostic_target_met=refinement["summary"]["fifteen"]["operational_overlap_target_met"],
                interpretation="Passed means artifact/recording/source-control integrity. Unresolved numerical and sampling diagnostics remain explicit and are not converted into passing scientific conclusions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.data.resolve())
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
