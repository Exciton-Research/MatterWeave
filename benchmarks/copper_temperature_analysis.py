#!/usr/bin/env python3
"""Analyze complete paired copper replicas without treating frames as replicas."""

import argparse
import csv
import gzip
import json
from math import log, sqrt
from pathlib import Path

import numpy as np

from benchmarks.copper_temperature import cases, branches, recovered
from benchmarks.fluid_free_energy import inefficiency
from benchmarks.followup_analysis import replica_interval
from benchmarks.research_followup import digest, write_json


def measurements(path):
    with gzip.open(path, "rt", newline="", encoding="ascii") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def interval_rows(rows, dt, discard, end):
    return [row for row in rows if round(discard/dt) <= row["step"] < round(end/dt)]


def describe(rows, dt, discard, end):
    selected = interval_rows(rows, dt, discard, end)
    if not selected:
        raise ValueError("analysis interval has no observations")
    keys = [key for key in selected[0] if key != "step"]
    means = {key: float(np.mean([row[key] for row in selected])) for key in keys}
    halves = [{key: float(np.mean([row[key] for row in part])) for key in keys}
              for part in (selected[:len(selected)//2], selected[len(selected)//2:])]
    blocks = []
    for start in np.arange(discard, end, 2.):
        part = interval_rows(rows, dt, float(start), min(float(start)+2., end))
        if part:
            blocks.append(dict(start_ps=float(start), means={key: float(np.mean([row[key] for row in part])) for key in keys}))
    correlation = {}
    for key in ("lattice", "temperature", "pressure"):
        values = [row[key] for row in selected]
        # Subtracting a rounded mean can give an exactly constant decimal
        # series a spurious nonzero variance. Detect the imposed constant
        # before estimating a time correlation; it supplies no uncertainty.
        correlation[key] = (dict(g=1., effective_samples=float(len(values)), constant=True,
            interpretation="Exactly constant recorded observable; this diagnostic is not a sample-count basis for uncertainty.")
            if min(values) == max(values) else inefficiency(values))
    return dict(observations=len(selected), means=means, halves=halves, blocks=blocks, correlation=correlation)


def stiffness(values, amplitude):
    """Cauchy stress slopes for engineering strains; pressures are compressive."""
    def delta(mode, key):
        return values[mode, 1][key]-values[mode, -1][key]
    return dict(C11=-delta("uniaxial_x", "pxx")/(2*amplitude),
                C12=-(delta("uniaxial_x", "pyy")+delta("uniaxial_x", "pzz"))/(4*amplitude),
                C44=-delta("simple_xy_shear", "pxy")/(2*amplitude),
                B=-delta("isotropic", "pressure")/(6*amplitude))


def expansion(low, high, delta_temperature):
    """Independent-group delta-method uncertainty with conservative df=3."""
    low, high = np.array(low), np.array(high)
    if len(low) != 4 or len(high) != 4 or min(low) <= 0 or min(high) <= 0 or delta_temperature <= 0:
        raise ValueError("expansion requires all four positive replica lengths at both temperatures")
    a, b = float(np.mean(low)), float(np.mean(high))
    value = log(b/a)/delta_temperature
    standard_error = sqrt(float(np.var(low, ddof=1))/(4*a*a)+float(np.var(high, ddof=1))/(4*b*b))/delta_temperature
    margin = 3.182446305*standard_error
    return dict(log_coefficient_per_K=value, standard_error=standard_error, lower=value-margin, upper=value+margin,
                ratio=b/a, relative_growth=b/a-1, low_mean_A=a, high_mean_A=b,
                sensitivity_all_combinations_per_K=[log(float(y/x))/delta_temperature for x in low for y in high],
                interpretation="Approximate independent-group delta method with conservative Student df=3. Cross-temperature combinations are sensitivity values, not sixteen independent replicas.")


def independent_difference(low, high):
    low, high = np.array(low), np.array(high)
    if len(low) != 4 or len(high) != 4:
        raise ValueError("independent differences require both complete four-replica groups")
    center = float(np.mean(high)-np.mean(low))
    standard_error = sqrt(float(np.var(low, ddof=1)+np.var(high, ddof=1))/4)
    margin = 3.182446305*standard_error
    return dict(mean=center, lower=center-margin, upper=center+margin, standard_error=standard_error,
                interpretation="Independent-group difference with conservative df=3; pointwise approximation, not paired temperature streams.")


def analyze(data, write=True):
    environment = json.loads((data/"environment.json").read_text())
    if environment["pilot"]:
        raise ValueError("pilot observations are excluded from production analysis")
    settings = environment["settings"]
    root_cases, branch_cases = cases(settings), branches(settings)
    for kind, count in (("npt", len(root_cases)), ("nvt", len(branch_cases))):
        collection = json.loads((data/(kind+"-collection.json")).read_text())
        if collection["failed"] or collection["planned"] != count or len(collection["cases"]) != count:
            raise ValueError("analysis requires the complete planned "+kind+" collection")
    published = json.loads((data/"published.json").read_text()) if (data/"published.json").exists() else None
    details, estimates, receipts = {}, [], {}
    for case in root_cases+branch_cases:
        folder = data/"raw"/case["name"]
        if published:
            record = published["cases"][case["name"]]
            for name, expected in record.items():
                if digest(folder/name) != expected:
                    raise ValueError("published case observation or receipt digest differs")
            receipt = json.loads((folder/"complete.json").read_text())
        else:
            receipt = recovered(folder)
        if receipt is None or receipt["name"] != case["name"]:
            raise ValueError("case lacks verified complete observations")
        receipts[case["name"]] = digest(folder/"complete.json")
        ensemble = "nvt" if "mode" in case else "npt"
        params = settings[ensemble]
        metrics = {}
        for engine, source in (("native", folder/"energies.csv.gz"), ("lammps", folder/"lammps/energies.csv.gz")):
            rows = measurements(source)
            if not all(np.isfinite(value) for row in rows for value in row.values()):
                raise ValueError("nonfinite observation retained; analysis requires finite records")
            expected = round(params["duration_ps"]/settings["observation_ps"])+1
            if len(rows) != expected or any(row["step"] != index*round(settings["observation_ps"]/settings["dt_ps"]) for index, row in enumerate(rows)):
                raise ValueError("observation count or cadence differs from protocol")
            metrics[engine] = describe(rows, settings["dt_ps"], params["discard_ps"], params["duration_ps"])
        details[case["name"]] = dict(case=case, ensemble=ensemble, metrics=metrics)
    for case in root_cases:
        amplitudes = [settings["nvt"]["strain"]]
        if case["side"] == settings["secondary_strain"]["supercell"] and case["replica"] == 0:
            amplitudes.append(settings["secondary_strain"]["strain"])
        for amplitude in amplitudes:
            record = dict(case, amplitude=amplitude, estimates={})
            for engine in ("native", "lammps"):
                values, halves = {}, [{}, {}]
                for mode in settings["nvt"]["modes"]:
                    for sign in (-1, 1):
                        name = f"{case['name']}-{mode}-{sign*amplitude:+g}"
                        metrics = details[name]["metrics"][engine]
                        values[mode, sign] = metrics["means"]
                        for index in range(2):
                            halves[index][mode, sign] = metrics["halves"][index]
                record["estimates"][engine] = dict(full=stiffness(values, amplitude), halves=[stiffness(value, amplitude) for value in halves])
            estimates.append(record)
    groups = []
    for side in settings["supercells"]:
        for temperature in settings["temperatures_K"]:
            selected = [row for row in root_cases if row["side"] == side and row["target"] == temperature]
            elastic = [row for row in estimates if row["side"] == side and row["target"] == temperature and row["amplitude"] == settings["nvt"]["strain"]]
            if len(elastic) != settings["replicas"]:
                raise ValueError("a stiffness group is incomplete")
            group = dict(particles=4*side**3, target_K=temperature, engines={})
            for engine in ("native", "lammps"):
                group["engines"][engine] = dict(npt={key: replica_interval(details[row["name"]]["metrics"][engine]["means"][key] for row in selected)
                    for key in ("lattice", "temperature", "pressure", "com_kinetic_fraction")},
                    stiffness_GPa={key: replica_interval(row["estimates"][engine]["full"][key] for row in elastic) for key in ("C11", "C12", "C44", "B")})
            group["paired_engine_difference_GPa"] = {key: replica_interval(row["estimates"]["native"]["full"][key]-row["estimates"]["lammps"]["full"][key] for row in elastic)
                                                      for key in ("C11", "C12", "C44", "B")}
            groups.append(group)
    expansion_groups, softening = [], []
    low, high = settings["temperatures_K"]
    for side in settings["supercells"]:
        for engine in ("native", "lammps"):
            lengths = [[details[row["name"]]["metrics"][engine]["means"]["lattice"] for row in root_cases if row["side"] == side and row["target"] == temperature] for temperature in (low, high)]
            expansion_groups.append(dict(particles=4*side**3, engine=engine, **expansion(*lengths, high-low)))
        # Temperature groups use disjoint streams, so differences are not paired replicas.
        for engine in ("native", "lammps"):
            a, b = [next(row for row in groups if row["particles"] == 4*side**3 and row["target_K"] == temperature)["engines"][engine]["stiffness_GPa"] for temperature in (low, high)]
            softening.append(dict(particles=4*side**3, engine=engine, difference_high_minus_low_GPa={key: b[key]["mean"]-a[key]["mean"] for key in a},
                                  difference_intervals_GPa={key: independent_difference(a[key]["replicas"], b[key]["replicas"]) for key in a},
                                  interpretation="Difference of independent four-replica groups; inspect the individual pointwise intervals. Replica numbers across temperatures are not paired streams."))
    report = dict(settings=settings, groups=groups, expansion=expansion_groups, softening=softening, replica_stiffness=estimates, cases=details,
                  receipt_sha256=receipts, protocol_sha256=environment["protocol_sha256"], analysis_sha256=digest(__file__),
                  interpretation="Finite-strain isothermal estimates; four independent root replicas per size/temperature. Sampling, finite-size, finite-strain, thermostat and material discrepancies are retained. Intervals are pointwise approximations with unverified coverage.")
    if write:
        write_json(data/"analysis.json", report)
    records = []
    for case in root_cases+branch_cases:
        ensemble = "NVT" if "mode" in case else "NPT"
        params = settings[ensemble.lower()]
        mean = details[case["name"]]["metrics"]["native"]["means"]
        condition = f"Cu-u3-{case['particles']}-{case['target']}-{ensemble}-"+str(case.get("mode", "base"))+"-"+str(case.get("amount", 0))
        records.append(dict(case, family="copper-temperature", model="Cu_u3.eam", dt=settings["dt_ps"], ensemble=ensemble,
            condition_id=condition, status="completed", result_directory="raw/"+case["name"], primary_metric=dict(label="Lattice" if ensemble == "NPT" else "Pressure", value=mean["lattice"] if ensemble == "NPT" else mean["pressure"], unit="angstrom" if ensemble == "NPT" else "GPa"),
            analysis_window=dict(discard_step=round(params["discard_ps"]/settings["dt_ps"]), end_step=round(params["duration_ps"]/settings["dt_ps"]), block_steps=round(2/settings["dt_ps"]))))
    if write:
        write_json(data/"summary.json", dict(protocol_sha256=environment["protocol_sha256"], count=len(records), failed=0, cases=records,
            limitations="Paired strain branches are not independent stiffness replicas. Classical Cu_u3.eam; isothermal finite-strain response, small cells and finite sampling. See the frozen protocol and complete analysis."))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.data.resolve())
    print(json.dumps(dict(groups=report["groups"], expansion=report["expansion"]), indent=2))


if __name__ == "__main__":
    main()
