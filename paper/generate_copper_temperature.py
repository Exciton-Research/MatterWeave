#!/usr/bin/env python3
"""Derive finite-temperature copper figures and tables from verified observations."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from benchmarks.followup_analysis import replica_interval
from benchmarks.research_followup import digest, write_json


PAPER = ROOT/"paper"
COLORS = {108: "#2775a5", 256: "#cc7434"}


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(PAPER/(stem+".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PAPER/(stem+".png"), dpi=180)
    plt.close(fig)


def error(axis, x, rows, **style):
    center = np.array([row["mean"] for row in rows])
    limits = np.array([[row["mean"]-row["lower"] for row in rows], [row["upper"]-row["mean"] for row in rows]])
    axis.errorbar(x, center, yerr=limits, capsize=3, **style)


def response(report):
    fig, axes = plt.subplots(3, 2, figsize=(6.5, 7.3))
    for side, color in COLORS.items():
        groups = [row for row in report["groups"] if row["particles"] == side]
        temperatures = [row["target_K"] for row in groups]
        for engine, marker, line in (("native", "o", "-"), ("lammps", "s", "--")):
            label = f"N={side}, "+("MatterWeave" if engine == "native" else "LAMMPS")
            style = dict(color=color, marker=marker, linestyle=line, markersize=4, label=label,
                         markerfacecolor=color if engine == "native" else "white", linewidth=1.)
            error(axes[0, 0], temperatures, [row["engines"][engine]["npt"]["lattice"] for row in groups], **style)
            for axis, key in zip(axes.flat[2:], ("C11", "C12", "C44", "B")):
                error(axis, temperatures, [row["engines"][engine]["stiffness_GPa"][key] for row in groups], **style)
    reference = report["settings"]["experiment"]["elastic"]
    for axis, key in zip(axes.flat[2:], ("C11", "C12", "C44", "B")):
        value = reference[key+"_GPa"] if key != "B" else (reference["C11_GPa"]+2*reference["C12_GPa"])/3
        axis.scatter([300], [value], marker="D", s=24, color="#333333", zorder=5, label="300-K ultrasonic context")
        axis.set(xlabel="Temperature (K)", ylabel=key+" (GPa)")
    axes[0, 0].set(xlabel="Temperature (K)", ylabel="Lattice parameter (angstrom)")
    expansion = report["expansion"]
    axis = axes[0, 1]
    for index, row in enumerate(expansion):
        axis.errorbar(index, row["log_coefficient_per_K"]*1e6,
            yerr=[[1e6*(row["log_coefficient_per_K"]-row["lower"])], [1e6*(row["upper"]-row["log_coefficient_per_K"])]],
            marker="o" if row["engine"] == "native" else "s", color=COLORS[row["particles"]], capsize=3)
    reference_rows = report["settings"]["experiment"]["expansion"]["rows"]
    coefficient = np.log((1+reference_rows[1]["relative_length"])/(1+reference_rows[0]["relative_length"]))/300
    axis.axhline(coefficient*1e6, color="#333333", linestyle=":", label="NIST SRM 736")
    axis.set_xticks(range(4), ["108 MW", "108 LMP", "256 MW", "256 LMP"], rotation=25)
    axis.set_ylabel("Log expansion (1e-6 / K)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 1].legend(fontsize=7)
    for axis, title in zip(axes.flat, ("A. Thermal dilation", "B. Matched-temperature expansion", "C. Longitudinal response", "D. Transverse response", "E. Simple shear", "F. Isotropic compression")):
        axis.set_title(title, fontsize=10); axis.grid(alpha=.2)
    save(fig, "copper-temperature-figure")


def diagnostics(report, drift):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.5))
    for temperature, color in ((300, "#2775a5"), (600, "#cc7434")):
        rows = [row for row in report["cases"].values() if row["ensemble"] == "npt" and row["case"]["particles"] == 256 and row["case"]["target"] == temperature]
        blocks = np.array([[block["means"]["lattice"] for block in row["metrics"]["native"]["blocks"]] for row in rows])
        times = [block["start_ps"]+1 for block in rows[0]["metrics"]["native"]["blocks"]]
        axes[0, 0].plot(times, blocks.mean(axis=0), "o-", color=color, label=f"{temperature} K")
        axes[0, 0].fill_between(times, blocks.min(axis=0), blocks.max(axis=0), color=color, alpha=.12)
    axes[0, 0].set(xlabel="2-ps block midpoint (ps)", ylabel="N=256 lattice (angstrom)")
    axes[0, 0].legend(fontsize=8)
    labels = []
    for index, group in enumerate(report["groups"]):
        labels.append(f"{group['particles']}/{group['target_K']}")
        rows = [row for row in report["replica_stiffness"] if row["particles"] == group["particles"] and row["target"] == group["target_K"] and row["amplitude"] == .005]
        for key, offset, marker in (("C44", -.08, "o"), ("B", .08, "s")):
            estimate = replica_interval(row["estimates"]["native"]["halves"][1][key]-row["estimates"]["native"]["halves"][0][key] for row in rows)
            error(axes[0, 1], [index+offset], [estimate], fmt=marker, color="#2775a5" if key == "C44" else "#cc7434", label=key if index == 0 else None)
    axes[0, 1].axhline(0, color="gray", linestyle="--")
    axes[0, 1].set_xticks(range(4), labels, rotation=25)
    axes[0, 1].set(xlabel="Atoms / temperature (K)", ylabel="Late - early stiffness (GPa)")
    axes[0, 1].legend(fontsize=8)
    for temperature, marker in ((300, "o"), (600, "s")):
        rows = [row for row in report["replica_stiffness"] if row["particles"] == 108 and row["replica"] == 0 and row["target"] == temperature]
        small, large = (next(row for row in rows if row["amplitude"] == value)["estimates"]["native"]["full"] for value in (.005, .01))
        axes[1, 0].plot(range(4), [large[key]-small[key] for key in ("C11", "C12", "C44", "B")], marker+"-", label=f"{temperature} K")
    axes[1, 0].axhline(0, color="gray", linestyle="--")
    axes[1, 0].set_xticks(range(4), ("C11", "C12", "C44", "B"))
    axes[1, 0].set_ylabel("h=.01 minus h=.005 (GPa)")
    axes[1, 0].legend(fontsize=8)
    for particles, color in COLORS.items():
        rows = [row for row in drift["cases"] if row["particles"] == particles]
        for engine, marker in (("native", "o-"), ("lammps", "s--")):
            axes[1, 1].loglog([row["dt_ps"]*1000 for row in rows], [row["engines"][engine]["maximum_recorded_energy_drift_eV_per_atom"] for row in rows], marker, color=color,
                            label=f"{particles}, "+("MW" if engine == "native" else "LMP"))
    axes[1, 1].set(xlabel="NVE timestep (fs)", ylabel="Recorded max energy drift (eV/atom)")
    axes[1, 1].set_xticks((1, 2, 4), ("1", "2", "4"))
    axes[1, 1].xaxis.set_minor_locator(NullLocator())
    axes[1, 1].legend(fontsize=7)
    for axis, title in zip(axes.flat, ("A. Replica block range", "B. Sampling-window sensitivity", "C. Single-replica strain sensitivity", "D. Same-phase timestep control")):
        axis.set_title(title, fontsize=10); axis.grid(alpha=.2)
    save(fig, "copper-temperature-diagnostics")


def throughput(report):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    for index, particles in enumerate((108, 256)):
        rows = [row for row in report["cases"] if row["particles"] == particles]
        for engine, offset, color in (("native", -.16, "#2775a5"), ("lammps", .16, "#cc7434")):
            for axis, key, factor in ((axes[0], "steps_per_second", 1), (axes[1], "process_peak_rss_KiB", 1/1024)):
                values = [row["engines"][engine][key]*factor for row in rows]
                axis.scatter(index+offset+np.array((-.035, 0, .035)), values, s=22, color=color, label=("MatterWeave" if engine == "native" else "LAMMPS") if index == 0 else None)
                axis.plot([index+offset-.06,index+offset+.06], [np.median(values)]*2, color=color)
    axes[0].set(yscale="log", ylabel="Integration steps per second")
    axes[1].set(ylabel="Per-process peak RSS (MiB)")
    for axis in axes:
        axis.set_xticks((0, 1), ("108 atoms", "256 atoms")); axis.grid(alpha=.2); axis.legend(fontsize=8)
    axes[0].set_title("A. Three isolated 2,000-step trials", fontsize=10)
    axes[1].set_title("B. Process memory, including setup", fontsize=10)
    save(fig, "copper-temperature-throughput")


def center_motion(report):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    for axis, particles in zip(axes, (108, 256)):
        for index, temperature in enumerate(report["settings"]["temperatures_K"]):
            rows = [row for row in report["cases"].values() if row["ensemble"] == "npt"
                    and row["case"]["particles"] == particles and row["case"]["target"] == temperature]
            values = [100*row["metrics"]["native"]["means"]["com_kinetic_fraction"] for row in rows]
            axis.scatter(index+np.linspace(-.13, .13, len(values)), values, s=23,
                         color=COLORS[particles], label="Independent roots" if index == 0 else None)
            axis.scatter([index], [np.mean(values)], marker="D", s=30, color="#222222",
                         label="Four-root mean" if index == 0 else None)
        axis.axhline(100/particles, color="gray", linestyle="--", label="Maxwell expectation 1/N")
        axis.set_xticks((0, 1), ("300", "600"))
        axis.set(xlabel="Target temperature (K)", ylabel="COM kinetic fraction (%)", title=f"N={particles}")
        axis.set_ylim(bottom=0); axis.grid(alpha=.2); axis.legend(fontsize=6.5)
    save(fig, "copper-temperature-center-motion")


def tables(report, timing):
    def pm(row, decimals=2):
        return f"${row['mean']:.{decimals}f}\\pm{(row['upper']-row['mean']):.{decimals}f}$"
    lines = [r"\begin{tabular}{rrlrrrr}", r"\toprule", r"$N$ & $T$ (K) & Engine & $C_{11}$ & $C_{12}$ & $C_{44}$ & $B$\\", r"\midrule"]
    for group in report["groups"]:
        for engine in ("native", "lammps"):
            stiffness = group["engines"][engine]["stiffness_GPa"]
            label = "MW" if engine == "native" else "LMP"
            lines.append(f"{group['particles']} & {group['target_K']} & {label} & "+" & ".join(pm(stiffness[key]) for key in ("C11","C12","C44","B"))+r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER/"generated/copper-temperature-stiffness.tex").write_text("\n".join(lines)+"\n")
    lines = [r"\begin{tabular}{rrllllr}", r"\toprule", r"$N$ & $T$ (K) & $a$ (MW, \AA) & $a$ (LMP, \AA) & MW $T$ (K) & MW $P$ (GPa) & $f_{\rm COM}$ (\%)\\", r"\midrule"]
    for group in report["groups"]:
        native, source = (group["engines"][engine]["npt"] for engine in ("native","lammps"))
        lines.append(f"{group['particles']} & {group['target_K']} & "+" & ".join((pm(native["lattice"],5),pm(source["lattice"],5),pm(native["temperature"],1),pm(native["pressure"],3),f"{100*native['com_kinetic_fraction']['mean']:.2f}"))+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/copper-temperature-lattice.tex").write_text("\n".join(lines)+"\n")
    lines = [r"\begin{tabular}{rlrrr}",r"\toprule",r"$N$ & Engine & Log expansion ($10^{-6}$ K$^{-1}$) & Lower & Upper\\",r"\midrule"]
    for row in report["expansion"]:
        label = "MW" if row["engine"] == "native" else "LMP"
        lines.append(f"{row['particles']} & {label} & "+" & ".join(f"{row[key]*1e6:.3f}" for key in ("log_coefficient_per_K","lower","upper"))+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/copper-temperature-expansion.tex").write_text("\n".join(lines)+"\n")
    lines = [r"\begin{tabular}{rlrrr}",r"\toprule",r"$N$ & Engine & Median steps/s & Range (steps/s) & Peak RSS range (MiB)\\",r"\midrule"]
    for particles in (108,256):
        rows = [row for row in timing["cases"] if row["particles"] == particles]
        for engine in ("native","lammps"):
            speeds=[row["engines"][engine]["steps_per_second"] for row in rows]; memory=[row["engines"][engine]["process_peak_rss_KiB"]/1024 for row in rows]
            label="MW" if engine == "native" else "LMP"
            lines.append(f"{particles} & {label} & {np.median(speeds):.2f} & {min(speeds):.2f}--{max(speeds):.2f} & {min(memory):.1f}--{max(memory):.1f}"+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (PAPER/"generated/copper-temperature-timing.tex").write_text("\n".join(lines)+"\n")
    expansion = {row["particles"]:row for row in report["expansion"] if row["engine"] == "native"}
    reference=report["settings"]["experiment"]["expansion"]["rows"]
    macros = dict(CuExpansionReference=np.log((1+reference[1]["relative_length"])/(1+reference[0]["relative_length"]))/300*1e6,
                  CuSmallExpansion=expansion[108]["log_coefficient_per_K"]*1e6,CuLargeExpansion=expansion[256]["log_coefficient_per_K"]*1e6)
    macros["CuLargeExpansionRelativeDifference"] = 100*(macros["CuLargeExpansion"]/macros["CuExpansionReference"]-1)
    for particles,label in ((108,"Small"),(256,"Large")):
        for bound in ("lower","upper"):
            macros["Cu"+label+"Expansion"+bound.capitalize()] = expansion[particles][bound]*1e6
    for group in report["groups"]:
        if group["particles"] != 256:continue
        suffix="Cold" if group["target_K"] == 300 else "Warm"
        macros["CuLargeLattice"+suffix]=group["engines"]["native"]["npt"]["lattice"]["mean"]
        macros["CuLargeShear"+suffix]=group["engines"]["native"]["stiffness_GPa"]["C44"]["mean"]
    commands=[]
    for key,value in macros.items():
        digits=5 if "Lattice" in key else 2 if "Shear" in key or "RelativeDifference" in key else 3
        commands.append(f"\\newcommand{{\\{key}}}{{{value:.{digits}f}}}\n")
    (PAPER/"generated/copper-temperature-numbers.tex").write_text("% Derived from complete copper temperature observations.\n"+"".join(commands))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"benchmarks/results/copper-temperature")
    args=parser.parse_args();data=args.data.resolve()
    evidence=json.loads((data/"evidence.json").read_text())
    for name,expected in evidence["artifacts"].items():
        if digest(data/name)!=expected:raise ValueError("changed study artifact: "+name)
    report=json.loads((data/"analysis.json").read_text())
    drift=json.loads((data/"controls/timestep/results.json").read_text());timing=json.loads((data/"controls/throughput/results.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    response(report);diagnostics(report,drift);throughput(timing);center_motion(report);tables(report,timing)
    files=[PAPER/(name+suffix) for name in ("copper-temperature-figure","copper-temperature-diagnostics","copper-temperature-throughput","copper-temperature-center-motion") for suffix in (".pdf",".png")]
    files += [PAPER/"generated"/("copper-temperature-"+name+".tex") for name in ("stiffness","lattice","expansion","timing","numbers")]
    write_json(PAPER/"copper-temperature-evidence.json",dict(source_evidence_sha256=digest(data/"evidence.json"),generator_sha256=digest(__file__),
        input_sha256={name:digest(data/name) for name in ("analysis.json","controls/timestep/results.json","controls/throughput/results.json")},
        helper_sha256={name:digest(ROOT/name) for name in ("benchmarks/research_followup.py","benchmarks/followup_analysis.py")},
        output_sha256={str(path.relative_to(PAPER)):digest(path) for path in files},versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__)))


if __name__=="__main__":main()
