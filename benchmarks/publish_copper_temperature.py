#!/usr/bin/env python3
"""Curate complete copper scalar records, verified phases and recorded movies."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.copper_temperature import ROOT, PROTOCOL, cases, branches, recovered
from benchmarks.copper_temperature_analysis import analyze
from benchmarks.research_followup import digest, write_json


def verify_controls(folder):
    report = json.loads((folder/"results.json").read_text())
    if report["failed"] or report["planned"] != 6 or len(report["cases"]) != 6:
        raise ValueError("incomplete control collection")
    local = []
    for path in sorted(folder.glob("*/result.json")):
        record = json.loads(path.read_text())
        for name, expected in record["source_sha256"].items():
            if digest(path.parent/name) != expected:
                raise ValueError("control observation or measurement changed")
        local.append(record)
    canonical = lambda rows: sorted(json.dumps(row, sort_keys=True) for row in rows)
    if len(local) != 6 or canonical(local) != canonical(report["cases"]):
        raise ValueError("aggregate controls differ from the six trial receipts")


def verify(out):
    evidence = json.loads((out/"evidence.json").read_text())
    for name, expected in evidence["artifacts"].items():
        if digest(out/name) != expected:
            raise ValueError("published artifact differs: "+name)
    original = json.loads((out/"analysis.json").read_text())
    repeated = analyze(out, write=False)
    for key in original:
        if key != "analysis_sha256" and original[key] != repeated[key]:
            raise ValueError("published reanalysis differs: "+key)
    source_controls = [json.loads((out/"raw"/case["name"]/"source-control/comparison.json").read_text()) for case in cases(original["settings"])]
    if len(source_controls) != 16 or not all(row["passed"] for row in source_controls):
        raise ValueError("a short deterministic source control did not pass")
    for name in ("timestep", "throughput"):
        verify_controls(out/"controls"/name)
    maxima = {key: max(row["errors"][index] for row in source_controls) for index, key in enumerate(source_controls[0]["fields"])}
    from matterweave_gui.trajectory import Trajectory
    from matterweave_gui.media import render_frame
    from matterweave.checkpoint import restart
    from PIL import Image
    import imageio_ffmpeg
    movies = {}
    for path in sorted(out.glob("*.mp4")):
        receipt = json.loads(path.with_suffix(".mp4.json").read_text())
        source = out/receipt["source"]
        trajectory = Trajectory(source)
        if receipt["trajectory_sha256"] != digest(source):
            raise ValueError("movie coordinate digest differs")
        if receipt["steps"] != [trajectory.steps[i] for i in receipt["frame_indices"]] or receipt["interpolation"] or receipt["time_unit"] != "ps":
            raise ValueError("movie receipt differs from recorded steps or physical units")
        reader = imageio_ffmpeg.read_frames(str(path)); next(reader)
        count = sum(1 for _ in reader)
        if count != len(receipt["frame_indices"]):
            raise ValueError("movie decoded frame count differs")
        with Image.open(path.with_suffix(".png")) as poster:
            expected = render_frame(trajectory[-1], dt=receipt["dt"], title=receipt["title"], time_unit="ps")
            if not np.array_equal(np.asarray(poster), np.asarray(expected)):
                raise ValueError("poster differs from the final source frame")
        frames = restart(source.parent/"checkpoint.npz", steps=0)
        try:
            phase = next(frames)
        finally:
            frames.close()
        if phase.step != trajectory.steps[-1] or not np.array_equal(phase.positions, np.asarray(trajectory[-1].positions)):
            raise ValueError("recorded final coordinates differ from the saved physical phase")
        movies[path.name] = dict(decoded_frames=count, final_step=trajectory.steps[-1], seconds=count/receipt["fps"], physical_duration_ps=trajectory.steps[-1]*receipt["dt"])
    if len(movies) != 2:
        raise ValueError("the two selected temperature movies are required")
    report = dict(passed=True, artifacts=len(evidence["artifacts"]), exact_reanalysis=True, npt_replicas=16, paired_nvt_branches=108,
                  short_source_controls=16, maximum_short_source_errors=maxima,
                  independent_roots_per_size_temperature=4, movies=movies,
                  interpretation="File, observation, source-phase and video integrity; not proof of equilibration, interval coverage or material accuracy.")
    write_json(out/"verification.json", report)
    return report


def publish(data, out, drift, timing):
    environment = json.loads((data/"environment.json").read_text())
    settings = environment["settings"]
    if environment["protocol_sha256"] != digest(PROTOCOL) or environment["pilot"]:
        raise ValueError("production protocol differs or observations are a pilot")
    original = json.loads((data/"analysis.json").read_text())
    if analyze(data, write=False) != original:
        raise ValueError("stored analysis differs from complete verified observations")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("environment.json", "npt-collection.json", "nvt-collection.json", "analysis.json", "summary.json"):
        shutil.copy2(data/name, out/name)
    shutil.copy2(PROTOCOL, out/"protocol.json")
    published = {}
    for case in cases(settings)+branches(settings):
        source, target = data/"raw"/case["name"], out/"raw"/case["name"]
        if recovered(source) is None:
            raise ValueError("unverified source case")
        target.mkdir(parents=True)
        names = ["run.json", "complete.json", "energies.csv.gz", "checkpoint.npz", "lammps/energies.csv.gz"]
        if "mode" not in case:
            names += ["branch-state.npz", "source-control/comparison.json"]
        if "mode" not in case and case["side"] == 3 and case["replica"] == 0:
            names.append("trajectory.dump.gz")
        for name in names:
            path = target/name; path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/name, path)
        published[case["name"]] = {name: digest(target/name) for name in ("complete.json", "energies.csv.gz", "lammps/energies.csv.gz")}
    write_json(out/"published.json", dict(cases=published, interpretation="Complete scalar observations and original receipts. Large source screens/inputs and unselected coordinates remain local; original hashes are retained. Reanalysis verifies the published observation bytes and receipts."))
    for source, name in ((drift, "timestep"), (timing, "throughput")):
        verify_controls(source)
        shutil.copytree(source, out/"controls"/name)
    from matterweave_gui.media import export_movie, render_frame
    from matterweave_gui.trajectory import Trajectory
    import PIL
    import imageio_ffmpeg
    write_json(out/"media-environment.json", dict(pillow=PIL.__version__, imageio_ffmpeg=imageio_ffmpeg.__version__,
        ffmpeg_version=imageio_ffmpeg.get_ffmpeg_version(), ffmpeg_sha256=digest(imageio_ffmpeg.get_ffmpeg_exe())))
    for temperature in settings["temperatures_K"]:
        name = f"cu-108-T{temperature}-r0"
        source = out/"raw"/name/"trajectory.dump.gz"
        movie = out/(name+".mp4")
        title = f"FCC copper | target {temperature} K | 108 atoms | recorded NPT"
        receipt = export_movie(source, movie, dt=settings["dt_ps"], fps=12, title=title, time_unit="ps")
        receipt["source"] = str(source.relative_to(out)); write_json(movie.with_suffix(".mp4.json"), receipt)
        render_frame(Trajectory(source)[-1], dt=settings["dt_ps"], title=title, time_unit="ps").save(movie.with_suffix(".png"))
    artifacts = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out/"evidence.json", dict(artifacts=artifacts, publisher_sha256=digest(__file__), protocol_sha256=digest(PROTOCOL),
        analysis_sha256=digest(ROOT/"benchmarks/copper_temperature_analysis.py"),
        media_sha256={name: digest(ROOT.parent/"matterweave-gui/matterweave_gui"/name) for name in ("media.py", "trajectory.py")}))
    return verify(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("publish", "verify"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--drift", type=Path)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    report = verify(args.out.resolve()) if args.kind == "verify" else publish(args.data.resolve(), args.out.resolve(), args.drift.resolve(), args.timing.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
