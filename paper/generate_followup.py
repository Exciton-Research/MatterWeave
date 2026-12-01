#!/usr/bin/env python3
"""Build thermal, overlap and copper figures and numerical manuscript inputs."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.copper_elasticity import young_modulus
from benchmarks.research_followup import ROOT, digest, write_json

PAPER = ROOT/"paper"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7})


def save_figure(fig, name):
    fig.savefig(PAPER/(name+".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PAPER/(name+".png"), dpi=180)
    plt.close(fig)


def thermal_figure(data, continuation):
    records = data["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), layout="constrained")
    ax = axes[0, 0]
    for row in continuation["cases"]:
        ax.plot([0, 1], [row["original_early_mean"], row["continued_late_mean"]], "o-", alpha=.7,
                label=f"Original replica {row['replica']}")
    ax.axhline(1.6, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=[0,1], xticklabels=["5-20", "20-100"], xlabel="Physical-time interval", ylabel="Mean temperature",
           title="A. Exact original-run continuation")
    ax.legend()
    ax = axes[0, 1]
    for i, group in enumerate(row for row in data["groups"] if row["model"] == "lj"):
        estimate = group["late"]
        ax.errorbar(i, estimate["mean"], yerr=[[estimate["mean"]-estimate["lower"]], [estimate["upper"]-estimate["mean"]]],
                    marker="o", capsize=3, color="C"+str(i))
    ax.axhline(1.6, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=range(4), xticklabels=[".001/cold", ".001/hot", ".002/cold", ".002/hot"],
           ylabel="Late temperature", title="B. Fresh LJ replicas (n=6)")
    ax.tick_params(axis="x", labelrotation=30)
    ax = axes[1, 0]
    ideal = [row for row in records if row["model"] == "ideal"]
    for i, dt in enumerate((.001, .002)):
        values = [row["observed_to_canonical_variance"] for row in ideal if row["dt"] == dt and row["initial_temperature"] == .2]
        ax.scatter([i]*len(values), values, alpha=.7)
    ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=[0,1], xticklabels=["dt=.001", "dt=.002"], ylabel="Observed / canonical variance",
           title="C. Ideal-gas kinetic control")
    ax = axes[1, 1]
    for group in data["groups"]:
        if group["model"] != "lj":
            continue
        ax.plot(np.arange(25,100,10), group["block_means"], "o-", markersize=3,
                label=f"{group['dt']}/{group['initial_temperature']}")
    ax.axhline(1.6, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Block midpoint time", ylabel="Mean across six replicas", title="D. Late ten-unit blocks")
    ax.legend(title="dt / initial T", ncols=2, fontsize=6, title_fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    save_figure(fig, "followup-thermal-figure")


def bridge_figure(first, refined):
    names = ("seven", "eight", "eleven", "fifteen")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), layout="constrained")
    for i, name in enumerate(names):
        estimates = [row["schedules"][name] for row in refined["replicas"] if row["schedules"][name]["status"] == "completed"]
        axes[0,0].scatter([i]*len(estimates), [min(row["reference"]["overlap"]["adjacent"]) for row in estimates], alpha=.75)
        axes[1,0].scatter([i]*len(estimates), [max(row["independent"]["maximum_profile_error"], 1e-16) for row in estimates], alpha=.75)
    axes[0,0].axhline(.01, linestyle="--", color="gray", linewidth=1)
    axes[0,0].set(yscale="log", ylabel="Minimum adjacent overlap", title="A. Four paired replicas")
    axes[1,0].axhline(2e-8, linestyle="--", color="gray", linewidth=1)
    axes[1,0].set(yscale="log", ylabel="Max independent profile difference / N", title="C. Unchanged numerical tolerance")
    for index, row in enumerate(refined["replicas"]):
        values = [row["schedules"][name]["reference"]["mbar_per_particle"] if row["schedules"][name]["status"] == "completed" else np.nan for name in names]
        axes[0,1].plot(range(4), values, "o-", markersize=3, label=f"r{row['replica']}")
    axes[0,1].set(ylabel="Reference MBAR excess F / N", title="B. Nested state sets, common frames")
    axes[0,1].legend(ncols=2)
    for label, report, color in (("11-state", first, "C1"), ("15-state", refined, "C0")):
        name = "eleven" if label == "11-state" else "fifteen"
        grid = np.array(report["settings"]["activations"])
        matrix = np.array([row["schedules"][name]["reference"]["overlap"]["adjacent"] for row in report["replicas"]])
        midpoint = (grid[1:]+grid[:-1])/2
        axes[1,1].plot(midpoint, np.mean(matrix, axis=0), "o-", markersize=3, label=label, color=color)
        axes[1,1].fill_between(midpoint, matrix.min(axis=0), matrix.max(axis=0), color=color, alpha=.12)
    axes[1,1].set(yscale="log", xlabel="Midpoint activation", ylabel="Adjacent overlap", title="D. Bottleneck and refinement")
    axes[1,1].legend()
    for ax in (axes[0,0], axes[0,1], axes[1,0]):
        ax.set(xticks=range(4), xticklabels=["7", "8", "11", "15"], xlabel="Sampled states")
    for ax in axes.flat:
        ax.grid(alpha=.15)
    save_figure(fig, "followup-bridge-figure")


def copper_figures(report):
    constants = report["primary_GPa"]
    references = report["experimental_context"]["rows"]
    fig = plt.figure(figsize=(7.2,6.2), layout="constrained")
    ax = fig.add_subplot(221)
    for particles, marker in ((108,"o"), (256,"x")):
        rows = [row for row in report["cases"] if row["particles"] == particles and row["strain"] == "base" and not row["jitter"]]
        rows.sort(key=lambda row: row["lattice_A"])
        x = [row["lattice_A"]**3/4 for row in rows]
        ax.plot(x, [row["energy_eV"]/particles for row in rows], marker+"-", markersize=3, linewidth=.7, label=f"Native N={particles}")
        if particles == 108:
            ax.plot(x, [row["lammps_energy_eV"]/particles for row in rows], "--", color="black", linewidth=.8, label="Matched LAMMPS")
    ax.set(xlabel="Volume per atom (angstrom cubed)", ylabel="Energy per atom (eV)", title="A. Static FCC equation of state")
    ax.legend()
    ax = fig.add_subplot(222)
    keys = ("C11", "C12", "C44", "B")
    x = np.arange(4)
    ax.bar(x-.25, [constants[key] for key in keys], .25, label="EAM, static 0 K")
    for i, row in enumerate(references):
        ax.bar(x+i*.25, [row[key+"_GPa"] for key in keys], .25, label=f"Experiment, {row['temperature_K']} K")
    ax.set(xticks=x, xticklabels=keys, ylabel="Stiffness (GPa)", title="B. Experimental temperature context")
    ax.legend()
    ax = fig.add_subplot(223, projection="polar")
    angles = np.linspace(0, 2*np.pi, 361)
    sets = [("EAM, 0 K", constants)]+[(f"Experiment, {row['temperature_K']} K", {key:row[key+"_GPa"] for key in keys}) for row in references]
    for label, row in sets:
        ax.plot(angles, [young_modulus(row, (np.cos(a), np.sin(a), 0)) for a in angles], label=label)
    ax.set_title("C. Young modulus in (001), GPa", pad=14)
    ax.set_rlabel_position(22.5)
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(224)
    directions = ((1,0,0),(1,1,0),(1,1,1))
    for i, (label, row) in enumerate(sets):
        ax.bar(np.arange(3)+(i-1)*.25, [young_modulus(row, direction) for direction in directions], .25, label=label)
    ax.set(xticks=range(3), xticklabels=["[100]","[110]","[111]"], ylabel="Young modulus (GPa)", title="D. Directional response")
    ax.legend(fontsize=6)
    save_figure(fig, "copper-response-figure")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")
    for particles, marker in ((108,"o"),(256,"s")):
        rows = [row for row in report["elastic"] if row["particles"] == particles]
        amplitudes = [row["amplitude"] for row in rows]
        axes[0].semilogx(amplitudes, [row["native"]["stress_GPa"]["C44"] for row in rows], marker+"-", label=f"Stress, N={particles}")
        axes[0].semilogx(amplitudes, [row["native"]["energy_GPa"]["C44"] for row in rows], marker+"--", label=f"Energy, N={particles}")
        maximum = [max(abs(row["native"]["stress_GPa"][key]-row["native"]["energy_GPa"][key]) for key in keys) for row in rows]
        axes[1].loglog(amplitudes, maximum, marker+"-", label=f"N={particles}")
    axes[0].set(xlabel="Strain amplitude", ylabel="C44 (GPa)", title="A. Independent derivative routes")
    axes[1].set(xlabel="Strain amplitude", ylabel="Max energy/stress difference (GPa)", title="B. Cancellation and finite-strain error")
    for ax in axes:
        ax.legend(fontsize=6)
        ax.grid(alpha=.15)
    save_figure(fig, "copper-convergence-figure")


def numbers(thermal, continuation, bridge, copper):
    result = {}
    def add(name, value, digits=4):
        result[name] = f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value)
    add("ThermalOriginalMean", continuation["original_interval"]["mean"])
    for key, suffix in (("mean","Mean"),("lower","Lower"),("upper","Upper")):
        add("ThermalContinued"+suffix, continuation["continued_interval"][key])
    groups = [row["late"]["mean"] for row in thermal["groups"] if row["model"] == "lj"]
    add("ThermalFreshLowest", min(groups)); add("ThermalFreshHighest", max(groups))
    for name in ("seven","eight","eleven","fifteen"):
        summary = bridge["summary"][name]
        label = name.capitalize()
        for key, suffix in (("mean","Mean"),("lower","Lower"),("upper","Upper")):
            add("Bridge"+label+suffix, summary["endpoints"][key] if summary["endpoints"] else "not estimated")
        add("Bridge"+label+"Matches", summary["independent_matches"])
    add("BridgeTargetStatus", "met" if bridge["summary"]["fifteen"]["operational_overlap_target_met"] else "not met")
    add("CopperLattice", copper["lattice_A"], 6)
    for name, value in copper["primary_GPa"].items():
        add("Copper"+{"C11":"COneOne","C12":"COneTwo","C44":"CFourFour","B":"Bulk"}[name], value, 3)
    add("CopperAnisotropy", copper["anisotropy"], 4)
    for name, value in copper["directional_young_GPa"].items():
        add("CopperYoung"+{"100":"OneZeroZero","110":"OneOneZero","111":"OneOneOne"}[name], value, 3)
    for name, value in copper["maximum_errors"].items():
        mantissa, exponent = f"{value:.2e}".split("e")
        result["CopperMax"+{"force":"Force","pressure":"Pressure","energy_per_particle":"Energy"}[name]] = mantissa+r"\times10^{"+str(int(exponent))+"}"
    content = "% Generated from the archived measured follow-up data.\n"+"".join("\\newcommand{\\"+name+"}{"+value+"}\n" for name,value in result.items())
    (PAPER/"generated/followup-numbers.tex").write_text(content, encoding="ascii")


def tables(thermal, bridge, copper):
    lines = [r"\begin{tabular}{llrrr}",r"\toprule",r"Model & $\Delta t$/initial $T$ & Mean & Lower & Upper\\",r"\midrule"]
    for group in thermal["groups"]:
        row = group["late"]
        lines.append(f"{group['model']} & {group['dt']}/{group['initial_temperature']} & {row['mean']:.4f} & {row['lower']:.4f} & {row['upper']:.4f}"+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/thermal-table.tex").write_text("\n".join(lines)+"\n")
    lines = [r"\begin{tabular}{lrrrr}",r"\toprule",r"States & $F_{\rm ex}/N$ & Lower & Upper & Independent matches\\",r"\midrule"]
    for name in ("seven","eight","eleven","fifteen"):
        row = bridge["summary"][name]; endpoint=row["endpoints"]
        size = {"seven":7,"eight":8,"eleven":11,"fifteen":15}[name]
        cells = " & ".join(f"{endpoint[key]:.4f}" for key in ("mean","lower","upper")) if endpoint else "-- & -- & --"
        lines.append(f"{size} & {cells} & {row['independent_matches']}/4"+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/bridge-table.tex").write_text("\n".join(lines)+"\n")
    lines = [r"\begin{tabular}{lrrrr}",r"\toprule",r"Property & Static EAM & 4.2-K context & Difference (\%) & 300-K context\\",r"\midrule"]
    low, room = copper["experimental_context"]["rows"]
    for key in ("C11","C12","C44","B"):
        value = copper["primary_GPa"][key]; reference=low[key+"_GPa"]
        label = "$C_{"+key[1:]+"}$" if key.startswith("C") else "$B$"
        lines.append(f"{label} & {value:.3f} & {reference:.2f} & {100*(value/reference-1):.2f} & {room[key+'_GPa']:.2f}"+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/copper-table.tex").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"benchmarks/results/research-followup")
    args = parser.parse_args()
    data = args.data.resolve()
    evidence = json.loads((data/"evidence.json").read_text())
    for name, expected in evidence["artifacts"].items():
        if digest(data/name) != expected:
            raise ValueError("recorded artifact changed: "+name)
    load = lambda name: json.loads((data/name).read_text())
    thermal, continuation = load("thermal/analysis.json"), load("continuation/summary.json")
    first, bridge, copper = load("bridge_eleven/analysis.json"), load("bridge_fifteen/analysis.json"), load("copper/results.json")
    thermal_figure(thermal, continuation)
    bridge_figure(first, bridge)
    copper_figures(copper)
    numbers(thermal, continuation, bridge, copper)
    tables(thermal, bridge, copper)
    names = ["followup-thermal-figure", "followup-bridge-figure", "copper-response-figure", "copper-convergence-figure"]
    files = [PAPER/(name+suffix) for name in names for suffix in (".pdf", ".png")]
    files += [PAPER/"generated"/name for name in ("thermal-table.tex","bridge-table.tex","copper-table.tex","followup-numbers.tex")]
    write_json(PAPER/"followup-evidence.json", dict(source_evidence_sha256=digest(data/"evidence.json"), generator_sha256=digest(__file__),
        helper_sha256={name:digest(ROOT/name) for name in ("benchmarks/copper_elasticity.py","benchmarks/research_followup.py")},
        input_sha256={name:digest(data/name) for name in ("thermal/analysis.json","continuation/summary.json","bridge_eleven/analysis.json","bridge_fifteen/analysis.json","copper/results.json")},
        output_sha256={str(path.relative_to(PAPER)):digest(path) for path in files},
        versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__)))


if __name__ == "__main__":
    main()
