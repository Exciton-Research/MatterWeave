"""Check a signed rotation curve and compare torsional chain dynamics with LAMMPS."""

import argparse
import csv
from dataclasses import replace
from itertools import product
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones
from matterweave.__main__ import example, torsion_positions
from matterweave.array_md import periodic_lj
from .lammps_compare import DT, compare_frames, lammps_run, matterweave_time, write_data


def rotation_scan(out):
    state, (_, _, _, dihedrals) = example("torsion")
    # A short cutoff isolates the angle-dependent energy in the NumPy engine.
    short_range = LennardJones(cutoff=.8)
    with (out / "rotation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("degrees", "analytic_energy", "python_energy", "numpy_energy",
                         "analytic_torque", "python_torque", "numpy_torque"))
        for angle in range(0, 361, 5):
            phi = radians(angle)
            state = replace(state, positions=torsion_positions(phi))
            scalar = dihedrals.evaluate(state)
            array = next(periodic_lj(state.positions, state.velocities, state.cell.lengths,
                                     model=short_range, dihedrals=dihedrals, steps=0))
            energy = 1.2 * (1 + cos(3*phi - radians(30)))
            torque = 3.6 * sin(3*phi - radians(30))
            # The x component of r cross F on bead four is the axial torque.
            arm = np.subtract(state.positions[3], state.positions[2])
            torques = [np.cross(arm, forces[3])[0] for forces in (scalar.forces, array.forces)]
            np.testing.assert_allclose([scalar.energy, array.potential_energy, *torques],
                                       [energy, energy, torque, torque], atol=1e-12, rtol=0)
            writer.writerow((angle, energy, scalar.energy, array.potential_energy, torque, *torques))


def chains(side):
    state, (bonds, model, angles, dihedrals) = example("torsion")
    origins = 8. * np.array(list(product(range(side), repeat=3)))
    x = (origins[:, None, :] + state.positions).reshape(-1, 3)
    v = np.random.default_rng(42).normal(0, .8, x.shape)
    v[:4] = state.velocities

    def replicate(groups):
        return tuple(tuple(i + offset for i in group) for offset in range(0, len(x), 4)
                     for group in groups)

    bonds = HarmonicBonds(replicate(bonds.bonds), bonds.stiffness, bonds.length)
    angles = HarmonicAngles(replicate(angles.angles), angles.stiffness, angles.theta0)
    dihedrals = FourierDihedrals(replicate(dihedrals.dihedrals), dihedrals.terms)
    return x, v, np.full(3, 8.*side), model, bonds, angles, dihedrals


def matched_trajectory(directory, lmp, x, v, box, model, bonds, angles, dihedrals):
    terms = dict(angles=angles, dihedrals=dihedrals)
    write_data(directory / "system.data", x, v, box, bonds, **terms)
    _, thermo = lammps_run(directory, lmp, bonds, 100, 10, 0, **terms)
    frames = periodic_lj(x, v, box, model=model, bonds=bonds, dt=DT, steps=100, **terms)
    return compare_frames(directory, frames, thermo, len(x), 100, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rotation_scan(args.out)
    with TemporaryDirectory() as tmp, (args.out / "accuracy.csv").open("w") as af, (
            args.out / "timing.csv").open("w") as tf:
        directory = Path(tmp)
        accuracy = csv.writer(af, lineterminator="\n")
        timing = csv.writer(tf, lineterminator="\n")
        accuracy.writerow(("case", "particles", "dihedrals", "frames", "position", "velocity", "force",
                           "pe_per_atom", "ke_per_atom", "total_per_atom"))
        timing.writerow(("particles", "dihedrals", "repeat", "steps", "mw_seconds", "lmp_seconds"))
        for side in (1, 4, 8):
            x, v, box, model, bonds, angles, dihedrals = chains(side)
            terms = dict(angles=angles, dihedrals=dihedrals)
            sampled, errors = matched_trajectory(directory, args.lmp, x, v, box, model, bonds, **terms)
            accuracy.writerow(("threefold", len(x), side**3, sampled, *errors))
            for repeat in range(1, 4):
                if repeat != 2:
                    mw = matterweave_time(x, v, box, bonds, 10, 100, **terms)
                lmp, _ = lammps_run(directory, args.lmp, bonds, 100, 0, 10, **terms)
                if repeat == 2:
                    mw = matterweave_time(x, v, box, bonds, 10, 100, **terms)
                timing.writerow((len(x), side**3, repeat, 100, mw, lmp))

        # Overlapping quartets, two signed phase shifts and a constant term.
        x, v, box, model, _, _, _ = chains(1)
        x = np.vstack((x, x[-1] + [1.2, .2, .3]))
        v = np.vstack((v, [.1, -.2, .05]))
        bonds = HarmonicBonds(tuple((i, i+1) for i in range(4)), 30., 1.3)
        angles = HarmonicAngles(tuple((i, i+1, i+2) for i in range(3)), 8., radians(90))
        dihedrals = FourierDihedrals(((0, 1, 2, 3), (1, 2, 3, 4)),
                                     ((1.2, 3, radians(30)), (-.4, 2, radians(-47)),
                                      (.3, 0, radians(15))))
        sampled, errors = matched_trajectory(directory, args.lmp, x, v, box, model, bonds,
                                             angles, dihedrals)
        accuracy.writerow(("overlapping", len(x), 2, sampled, *errors))


if __name__ == "__main__":
    main()
