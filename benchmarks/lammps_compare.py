"""Matched single-core verification and timing against the external lmp executable."""

import argparse
import csv
from itertools import product
from math import degrees
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import HarmonicBonds, LennardJones
from matterweave.array_md import periodic_lj

DT = .002
MODEL = LennardJones(skin=.3)


def system(kind, side, seed):
    spacing = 1.3
    sites = np.array(list(product(range(side), repeat=3)), dtype=float)
    if kind == "dense":
        spacing = (4/.8442)**(1/3)
        basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        sites = (sites[:, None] + basis).reshape(-1, 3)
    box = np.full(3, side * spacing)
    rng = np.random.default_rng(seed)
    x = (spacing * sites + rng.uniform(-.025, .025, sites.shape)) % box
    v = rng.normal(0, .8, x.shape)
    v -= v.mean(axis=0)
    bonds = None
    if kind == "chains":
        bonds = HarmonicBonds(tuple((i, i+1) for i in range(len(x)) if (i+1) % side),
                              stiffness=30., length=1.25)
    return x, v, box, bonds


def write_data(path, x, v, box, bonds, angles=None, dihedrals=None, *,
               types=None, type_masses=(1.,)):
    with path.open("w") as f:
        print("MatterWeave matched initial state\n", file=f)
        print(f"{len(x)} atoms\n{len(type_masses)} atom types", file=f)
        if bonds:
            print(f"{len(bonds.bonds)} bonds\n1 bond types", file=f)
        if angles:
            print(f"{len(angles.angles)} angles\n1 angle types", file=f)
        if dihedrals:
            print(f"{len(dihedrals.dihedrals)} dihedrals\n1 dihedral types", file=f)
        for axis, length in zip("xyz", box):
            print(f"0 {length:.17g} {axis}lo {axis}hi", file=f)
        print("\nMasses\n", file=f)
        for label, mass in enumerate(type_masses, 1):
            print(label, format(mass, ".17g"), file=f)
        print("\nAtoms\n", file=f)
        for i, row in enumerate(x, 1):
            label = 1 if types is None else types[i-1]
            fields = (i, 1, label) if bonds or angles or dihedrals else (i, label)
            print(*fields, *(format(z, ".17g") for z in row), file=f)
        print("\nVelocities\n", file=f)
        for i, row in enumerate(v, 1):
            print(i, *(format(z, ".17g") for z in row), file=f)
        if bonds:
            print("\nBonds\n", file=f)
            for n, (a, b) in enumerate(bonds.bonds, 1):
                print(n, 1, a+1, b+1, file=f)
        for title, groups in (("Angles", angles.angles if angles else ()),
                              ("Dihedrals", dihedrals.dihedrals if dihedrals else ())):
            if groups:
                print(f"\n{title}\n", file=f)
                for n, group in enumerate(groups, 1):
                    print(n, 1, *(i+1 for i in group), file=f)


def lammps_run(directory, lmp, bonds, steps, every, warm, angles=None, dihedrals=None,
               pair_commands=None, fix_commands=(), special_lj=(1, 1, 1), pressure=False):
    style = "bond" if bonds else "atomic"
    if angles or dihedrals:
        style = "molecular"
    lines = ["units lj", "boundary p p p", f"atom_style {style}", "read_data system.data"]
    lines += pair_commands or ["pair_style lj/cut 2.5", "pair_coeff 1 1 1 1", "pair_modify shift yes tail no"]
    lines += ["neighbor 0.3 bin", "neigh_modify every 1 delay 0 check yes"]
    if bonds or angles or dihedrals:
        lines += ["special_bonds lj " + " ".join(map(str, special_lj))]
    if bonds:
        lines += ["bond_style harmonic",
                  f"bond_coeff 1 {bonds.stiffness/2} {bonds.length}"]
    if angles:
        lines += ["angle_style harmonic", f"angle_coeff 1 {angles.stiffness/2} {degrees(angles.theta0)}"]
    if dihedrals:
        coeffs = " ".join(f"{k} {n} {degrees(phase):.17g}" for k, n, phase in dihedrals.terms)
        lines += ["dihedral_style fourier", f"dihedral_coeff 1 {len(dihedrals.terms)} {coeffs}"]
    lines += list(fix_commands)
    thermo_style = "thermo_style custom step pe ke etotal"
    columns = ["Step", "PotEng", "KinEng", "TotEng"]
    if pressure:
        thermo_style += " press pxx pyy pzz pxy pxz pyz"
        columns.extend("Press Pxx Pyy Pzz Pxy Pxz Pyz".split())
    lines += ["fix integrate all nve", f"timestep {DT}", thermo_style,
              "thermo_modify norm no format float %.17g", f"thermo {every or steps}"]
    if every:
        lines += [f"dump sample all custom {every} dump id xu yu zu vx vy vz fx fy fz",
                  "dump_modify sample sort id format float %.17g"]
    if warm:
        lines += [f"run {warm}"]
    lines += [f"run {steps}" + (" pre no" if warm else "")]
    (directory/"in.run").write_text("\n".join(lines)+"\n")
    proc = subprocess.run([lmp, "-in", "in.run", "-log", "none"], cwd=directory,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-4000:])
    seconds = float(re.findall(r"Loop time of (\S+)", proc.stdout)[-1])
    thermos = {}
    in_thermo = False
    for line in proc.stdout.splitlines():
        fields = line.split()
        if fields == columns:
            in_thermo = True
        elif line.startswith("Loop time"):
            in_thermo = False
        elif in_thermo and len(fields) == len(columns) and fields[0].isdigit():
            thermos[int(fields[0])] = list(map(float, fields[1:]))
    return seconds, thermos


def numerics(directory, lmp, kind, side, steps, seed):
    x, v, box, bonds = system(kind, side, seed)
    write_data(directory/"system.data", x, v, box, bonds)
    every = 10
    _, thermo = lammps_run(directory, lmp, bonds, steps, every, 0)
    frames = periodic_lj(x, v, box, model=MODEL, bonds=bonds, dt=DT, steps=steps)
    sampled, errors = compare_frames(directory, frames, thermo, len(x), steps, every)
    return [kind, len(x), seed, sampled, *errors]


def compare_frames(directory, frames, thermo, count, steps, every):
    snapshots = iter((directory/"dump").read_text().splitlines())
    errors = np.zeros(6)
    sampled = 0
    for frame in frames:
        if frame.step % every:
            continue
        if next(snapshots) != "ITEM: TIMESTEP" or int(next(snapshots)) != frame.step:
            raise ValueError(f"Unexpected dump timestep at step {frame.step}")
        if next(snapshots) != "ITEM: NUMBER OF ATOMS" or int(next(snapshots)) != count:
            raise ValueError(f"Unexpected particle count at step {frame.step}")
        for _ in range(4):
            next(snapshots)
        if next(snapshots) != "ITEM: ATOMS id xu yu zu vx vy vz fx fy fz":
            raise ValueError("Unexpected columns in LAMMPS dump")
        atoms = np.array([next(snapshots).split() for _ in range(count)], dtype=float)
        np.testing.assert_array_equal(atoms[:, 0], np.arange(1, count+1))
        u, k, e = thermo[frame.step]
        current = [np.max(abs(actual-reference)) for actual, reference in
                   ((frame.positions, atoms[:, 1:4]), (frame.velocities, atoms[:, 4:7]),
                    (frame.forces, atoms[:, 7:10]))]
        current += [abs(frame.potential_energy-u)/count, abs(frame.kinetic_energy-k)/count,
                    abs(frame.potential_energy+frame.kinetic_energy-e)/count]
        errors = np.maximum(errors, current)
        sampled += 1
    if sampled != steps // every + 1 or next(snapshots, None) is not None:
        raise ValueError("Incomplete or mismatched trajectories")
    if not np.all(errors < 1e-8):
        raise AssertionError(f"Maximum absolute discrepancies: {errors}")
    return sampled, errors


def matterweave_time(x, v, box, bonds, warm, steps, *, model=MODEL, **terms):
    frames = periodic_lj(x, v, box, model=model, bonds=bonds, dt=DT, steps=warm + steps, **terms)
    for _ in range(warm + 1):
        next(frames)
    start = perf_counter()
    for _ in frames:
        pass
    return perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with (args.out/"accuracy.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("system particles seed samples pos vel force pe_per_atom ke_per_atom total_per_atom".split())
            for seed in (42, 73, 113):
                for kind, side in (("fluid", 5), ("dense", 4), ("chains", 6)):
                    writer.writerow(numerics(directory, args.lmp, kind, side, 100, seed))
                    f.flush()
        with (args.out/"timing.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("system particles repeat steps mw_seconds lmp_seconds".split())
            for kind, side in (("fluid", 8), ("fluid", 16), ("fluid", 32),
                               ("fluid", 48), ("dense", 8), ("chains", 16)):
                x, v, box, bonds = system(kind, side, 42)
                write_data(directory/"system.data", x, v, box, bonds)
                for repeat in range(3):
                    if repeat % 2 == 0:
                        mw = matterweave_time(x, v, box, bonds, 10, 60)
                    lmp, _ = lammps_run(directory, args.lmp, bonds, 60, 0, 10)
                    if repeat % 2:
                        mw = matterweave_time(x, v, box, bonds, 10, 60)
                    writer.writerow([kind, len(x), repeat+1, 60, mw, lmp])
                    f.flush()


if __name__ == "__main__":
    main()
