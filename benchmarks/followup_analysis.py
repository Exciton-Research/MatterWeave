#!/usr/bin/env python3
"""Analyze independent-replica thermal controls and nested bridge schedules."""

import argparse
import csv
import hashlib
import io
import json
import logging
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from benchmarks.fluid_conditioning import conditioned_analysis
from benchmarks.fluid_free_energy import analyze_windows, inefficiency, interval
from benchmarks.fluid_independent import compare, observations
from benchmarks.research_followup import digest, write_json


def replica_interval(values):
    values = list(map(float, values))
    if len(values) == 1:
        return dict(mean=values[0], lower=None, upper=None, replicas=values, n=1)
    result = interval(values)
    result["n"] = len(values)
    return result


def thermal_analysis(folder):
    env = json.loads((folder/"environment.json").read_text())
    settings = env["settings"]
    collection = json.loads((folder/"collection.json").read_text())
    published = (folder/"published.json").exists()
    records = []
    for case in sorted(collection["cases"], key=lambda row: row["name"]):
        if case["status"] != "completed":
            records.append(case)
            continue
        directory = folder/case["result_directory"]
        for name, expected in case["sha256"].items():
            if published and name != "energies.csv":
                continue
            if digest(directory/name) != expected:
                raise ValueError("thermal output digest differs: "+str(directory/name))
        with (directory/"energies.csv").open() as stream:
            data = list(csv.DictReader(stream))
        steps = np.array([int(row["step"]) for row in data])
        temperatures = np.array([float(row["temperature"]) for row in data])
        dt = case["dt"]
        end = round(settings["duration"]/dt)
        if steps[-1] != end or not np.isfinite(temperatures).all():
            raise ValueError("incomplete or nonfinite thermal observations")
        def select(lower, upper):
            return temperatures[(steps >= round(lower/dt)) & (steps < round(upper/dt))]
        late = select(20., 100.)
        blocks = [float(np.mean(select(20.+10*i, 30.+10*i))) for i in range(8)]
        record = dict(case, early_mean=float(np.mean(select(5., 20.))), late_mean=float(np.mean(late)),
                      late_variance=float(np.var(late, ddof=1)), block_means=blocks,
                      late_first_half=float(np.mean(select(20., 60.))), late_second_half=float(np.mean(select(60., 100.))),
                      late_correlation=inefficiency(late), metrics=dict(mean_temperature=float(np.mean(late)), block_means=blocks))
        if case["model"] == "ideal":
            expected = 2*settings["temperature"]**2/(3*settings["particles"])
            pressures = np.array([float(row["pressure"]) for row in data])
            record.update(canonical_temperature_variance=expected, observed_to_canonical_variance=record["late_variance"]/expected,
                          ideal_pressure_error=float(np.max(abs(pressures-settings["density"]*temperatures))))
        records.append(record)
    groups, contrasts = [], []
    for model in settings["models"]:
        for dt in settings["timesteps"]:
            for initial in settings["initial_temperatures"]:
                group = [r for r in records if r["status"] == "completed" and (r["model"], r["dt"], r["initial_temperature"]) == (model, dt, initial)]
                if len(group) != settings["replicas"]:
                    groups.append(dict(model=model, dt=dt, initial_temperature=initial, incomplete=True))
                    continue
                groups.append(dict(model=model, dt=dt, initial_temperature=initial,
                                   early=replica_interval(r["early_mean"] for r in group),
                                   late=replica_interval(r["late_mean"] for r in group),
                                   block_means=[float(np.mean([r["block_means"][i] for r in group])) for i in range(8)],
                                   drift_halves=replica_interval(r["late_second_half"]-r["late_first_half"] for r in group)))
            paired = []
            for replica in range(settings["replicas"]):
                pair = [r for r in records if r["status"] == "completed" and (r["model"], r["dt"], r["replica"]) == (model, dt, replica)]
                pair.sort(key=lambda row: row["initial_temperature"])
                if len(pair) == 2:
                    paired.append(pair[1]["late_mean"]-pair[0]["late_mean"])
            if len(paired) == settings["replicas"]:
                contrasts.append(dict(model=model, dt=dt, kind="paired hot minus cold", interval=replica_interval(paired)))
        for initial in settings["initial_temperatures"]:
            paired = []
            for replica in range(settings["replicas"]):
                pair = [r for r in records if r["status"] == "completed" and (r["model"], r["initial_temperature"], r["replica"]) == (model, initial, replica)]
                pair.sort(key=lambda row: row["dt"])
                if len(pair) == 2:
                    paired.append(pair[1]["late_mean"]-pair[0]["late_mean"])
            if len(paired) == settings["replicas"]:
                contrasts.append(dict(model=model, initial_temperature=initial, kind="coarse minus fine timestep", interval=replica_interval(paired)))
    result = dict(settings=settings, cases=records, groups=groups, contrasts=contrasts,
                  protocol_sha256=env["protocol_sha256"], analysis_sha256=digest(__file__),
                  interpretation="Half-open physical-time intervals. Independent replicas supply approximate pointwise Student intervals; correlated time samples and blocks are not independent replicas. No calibrated coverage or universal equivalence claim.")
    write_json(folder/"analysis.json", result)
    gui = []
    for record in records:
        gui.append(dict(record, family="temperature", target=settings["temperature"],
                        primary_metric=dict(label="Late mean temperature", value=record.get("late_mean"), unit="reduced"),
                        analysis_window=dict(discard_step=round(20/record["dt"]), end_step=round(100/record["dt"]),
                                             block_steps=round(10/record["dt"]))))
    write_json(folder/"summary.json", dict(cases=gui, failed=collection["failed"], count=len(gui), protocol_sha256=env["protocol_sha256"],
               limitations="Six independent replicas per condition. Late window [20,100), eight correlated time blocks. Student intervals across replicas are descriptive; block variation does not prove equilibration."))
    return result


def subset(windows, keep):
    return [{key: np.array(value)[:, keep].tolist() if key == "energy" else value
             for key, value in windows[index].items()} for index in keep]


def bridge_analysis(folder):
    env = json.loads((folder/"environment.json").read_text())
    settings = env["settings"]
    k = len(settings["activations"])
    collection = json.loads((folder/"collection.json").read_text())
    if collection["failed"]:
        raise ValueError("retain the failed collection; a complete fixed design is required for nested analysis")
    published = json.loads((folder/"published.json").read_text()) if (folder/"published.json").exists() else None
    for name in ("samples.csv", "structure.csv"):
        if published is not None:
            if digest(folder/name) != published[name.replace(".csv", "_sha256")]:
                raise ValueError("published observation digest differs")
            continue
        merged = hashlib.sha256()
        for replica in range(settings["replicas"]):
            directory = folder/"replicas"/str(replica)
            receipt = json.loads((directory/"complete.json").read_text())
            if digest(directory/name) != receipt[name.replace(".csv", "_sha256")]:
                raise ValueError("replica observation digest differs")
            with (directory/name).open("rb") as stream:
                header = stream.readline()
                if replica == 0:
                    merged.update(header)
                for block in iter(lambda: stream.read(1024*1024), b""):
                    merged.update(block)
        if merged.hexdigest() != digest(folder/name):
            raise ValueError("merged observations differ from verified replica records")
    data = observations(folder, k)
    results = []
    schedules = [("eleven", settings["activations"]), ("eight", settings["retained_eight"]), ("seven", settings["retained_seven"])]
    if "retained_eleven" in settings:
        schedules[0] = ("fifteen", settings["activations"])
        schedules.insert(1, ("eleven", settings["retained_eleven"]))
    for replica in range(settings["replicas"]):
        windows = [data[0, replica, i] for i in range(k)]
        expected = round(settings["production_time"]/settings["sample_interval"])
        if any(len(window["energy"]) != expected for window in windows):
            raise ValueError("bridge windows do not contain the planned observations")
        diagnostic = analyze_windows(windows, settings, mbar=False)
        strides = [ceil(max(entry[name]["g"] for name in ("energy", "kinetic", "acceptance", "structure"))) for entry in diagnostic["correlation"]]
        if "fixed_common_strides" in settings:
            for index, activation in enumerate(settings["retained_eleven"]):
                strides[settings["activations"].index(activation)] = settings["fixed_common_strides"][replica][index]
        record = dict(replica=replica, strides=strides, schedules={})
        for label, grid in schedules:
            keep = [settings["activations"].index(value) for value in grid]
            selected = subset(windows, keep)
            local = dict(settings, activations=grid)
            messages = io.StringIO()
            handler = logging.StreamHandler(messages)
            logger = logging.getLogger("pymbar")
            logger.addHandler(handler)
            try:
                with conditioned_analysis():
                    reference = analyze_windows(selected, local, fixed_strides=[strides[i] for i in keep])
                    prefixes = []
                    for count in (160, 320):
                        estimate = reference if count == expected else analyze_windows(
                            [{key: value[:count] for key, value in window.items()} for window in selected], local,
                            fixed_strides=[strides[i] for i in keep])
                        prefixes.append(dict(production_time=count*settings["sample_interval"], mbar_per_particle=estimate["mbar_per_particle"],
                                             bar_per_particle=estimate["bar_per_particle"]))
                independent = compare(windows, reference, settings, keep)
                record["schedules"][label] = dict(status="completed", reference=reference, independent=independent, prefixes=prefixes)
            except Exception as exc:
                record["schedules"][label] = dict(status="failed", error=str(exc))
            finally:
                logger.removeHandler(handler)
                record["schedules"][label]["solver_messages"] = messages.getvalue()
            print(json.dumps(dict(replica=replica, schedule=label, status=record["schedules"][label]["status"])), flush=True)
        results.append(record)
    summaries = {}
    for name, _ in schedules:
        complete = [row["schedules"][name] for row in results if row["schedules"][name]["status"] == "completed"]
        summaries[name] = dict(completed=len(complete), planned=settings["replicas"],
            independent_matches=sum(row["independent"]["passed"] for row in complete),
            endpoints=replica_interval(row["reference"]["mbar_per_particle"] for row in complete) if len(complete) == settings["replicas"] and len(complete) >= 2 else None,
            minimum_adjacent_overlap=[min(row["reference"]["overlap"]["adjacent"]) for row in complete],
            maximum_log_cut_imbalance=[row["independent"]["source_cut_flow"]["maximum_absolute_log_flow_imbalance"] for row in complete])
        if name == "fifteen":
            summaries[name]["operational_overlap_target_met"] = len(complete) == settings["replicas"] and all(value >= .01 for value in summaries[name]["minimum_adjacent_overlap"])
    import pymbar
    import scipy
    report = dict(settings=settings, replicas=results, summary=summaries, samples_sha256=digest(folder/"samples.csv"),
                  structure_sha256=digest(folder/"structure.csv"), analysis_sha256=digest(__file__),
                  protocol_sha256=env["protocol_sha256"], independent_versions=dict(pymbar=pymbar.__version__, scipy=scipy.__version__, numpy=np.__version__),
                  interpretation="Identical retained frames in nested schedules. Keep all independent mismatches and numerical failures. Four fresh replicas and finite prefixes do not establish equilibration, absolute accuracy or an optimal grid.")
    write_json(folder/"analysis.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("thermal", "bridge"))
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    (thermal_analysis if args.kind == "thermal" else bridge_analysis)(args.data.resolve())


if __name__ == "__main__":
    main()
