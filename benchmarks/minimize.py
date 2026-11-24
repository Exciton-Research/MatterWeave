"""Compare CG minima with an external LAMMPS executable in reduced units."""

import argparse
import csv
from itertools import combinations
from math import dist
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell, HarmonicAngles, HarmonicBonds, LennardJones, MinimizationSettings, State, minimize
from matterweave.runfile import read_run
from .lammps_compare import write_data


def compare(directory, lmp, name, state, terms):
    settings = MinimizationSettings(ftol=1e-6, etol=0., maxiter=500, maxeval=5000, dmax=.1)
    result = minimize(state, terms, settings)
    bonds = next((t for t in terms if isinstance(t, HarmonicBonds)), None)
    angles = next((t for t in terms if isinstance(t, HarmonicAngles)), None)
    pair, = [t for t in terms if isinstance(t, LennardJones)]
    write_data(directory/"system.data", state.positions, state.velocities, state.cell.lengths, bonds, angles)
    commands = ["units lj", "atom_style molecular" if bonds else "atom_style atomic",
                "read_data system.data", f"pair_style lj/cut {pair.cutoff}",
                f"pair_coeff 1 1 {pair.epsilon} {pair.sigma}", "pair_modify shift yes tail no"]
    if bonds:
        commands += ["special_bonds lj " + " ".join(map(str, pair.special_bonds.lj)),
                     "bond_style harmonic", f"bond_coeff 1 {bonds.stiffness/2} {bonds.length}"]
    if angles:
        commands += ["angle_style harmonic", f"angle_coeff 1 {angles.stiffness/2} {np.degrees(angles.theta0)}"]
    commands += ["min_style cg", f"min_modify dmax {settings.dmax} norm two",
                 "thermo_style custom step pe fnorm", "thermo_modify norm no format float %.17g",
                 f"minimize {settings.etol} {settings.ftol} {settings.maxiter} {settings.maxeval}",
                 "write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g"]
    (directory/"in.min").write_text("\n".join(commands)+"\n")
    proc = subprocess.run([lmp, "-in", "in.min", "-log", "none"], cwd=directory,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-4000:])
    stop = next(line.split("=", 1)[1].strip() for line in proc.stdout.splitlines()
                if "Stopping criterion =" in line)
    thermo = [s.split() for s in proc.stdout.splitlines() if len(s.split()) == 3 and s.split()[0].isdigit()]
    energy = float(thermo[-1][1])
    data = np.loadtxt(directory/"final.dump", skiprows=9)
    np.testing.assert_array_equal(data[:, 0], np.arange(1, len(state.ids)+1))
    residual = np.linalg.norm(data[:, 4:])
    error = abs(result.evaluation.energy-energy)
    # Both small structures lie inside one image throughout the relaxation.
    distances = [(dist(result.state.positions[i], result.state.positions[j]),
                  dist(data[i, 1:4], data[j, 1:4])) for i, j in combinations(range(len(state.ids)), 2)]
    distance_error = max(abs(a-b) for a, b in distances)
    if (result.force_norm > settings.ftol or residual > settings.ftol or
            error > 1e-10 or distance_error > 1e-6):
        raise AssertionError((name, result.reason, stop, result.force_norm, residual, error, distance_error))
    if name == "pair":
        for r in distances[0]:
            np.testing.assert_allclose(r, 2**(1/6), atol=2e-8, rtol=0)
    return (name, result.iterations, result.evaluations, result.reason, stop, result.force_norm,
            residual, result.evaluation.energy, energy, distance_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chain = read_run(Path(__file__).resolve().parents[1]/"examples"/"relax-chain.json")
    pair = State((0, 1), (1., 1.), ((1., 1., 1.), (1.92, 1., 1.)), ((0.,)*3,)*2, Cell((8.,)*3))
    with TemporaryDirectory() as tmp:
        rows = [compare(Path(tmp), args.lmp, name, state, terms) for name, state, terms in
                (("pair", pair, (LennardJones(),)), ("chain", chain.state, chain.potentials))]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("case mw_iterations mw_evaluations mw_stop lmp_stop mw_fnorm lmp_fnorm "
                        "mw_energy lmp_energy max_distance_difference".split())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
