"""Compare whole-cell pressures and shear components against LAMMPS."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell, SpecialBonds, State, pressure_tensor, velocity_verlet
from matterweave.array_md import periodic_md
from .lammps_compare import DT, lammps_run, write_data
from .mixture import pair_settings
from .torsion import chains


def compare(directory, lmp, case):
    x, v, box, _, bonds, angles, dihedrals = chains(2)
    # Shear all groups before wrapping several chains across box faces.
    x[:, 1] += .12*x[:, 0]
    x = (x + [13., 12., 13.]) % box
    types = np.tile([1, 2, 1, 2], len(x)//4)
    masses = np.array([1., 2.])
    model, commands = pair_settings("explicit")
    weights = (.2, .6, .85)
    if case == "ideal":
        model = bonds = angles = dihedrals = None
        commands = ["pair_style zero 2.5", "pair_coeff * *"]
    else:
        model = replace(model, special_bonds=SpecialBonds(bonds.bonds, weights))
    write_data(directory/"system.data", x, v, box, bonds, angles, dihedrals, types=types, type_masses=masses)
    _, reference = lammps_run(directory, lmp, bonds, 100, 10, 0, angles, dihedrals,
                              pair_commands=commands, special_lj=weights, pressure=True)
    masses = masses[types-1]
    state = State(range(len(x)), masses, x, v, Cell(box), types=types)
    terms = [term for term in (model, bonds, angles, dihedrals) if term is not None]
    for engine in ("python", "numpy-1", "numpy-2"):
        if engine == "python":
            serial = velocity_verlet(state, terms, DT, 100, virial=True)
            samples = ((s.step, pressure_tensor(s, ev)) for s, ev in serial if s.step % 10 == 0)
        else:
            frames = periodic_md(x, v, box, masses=masses, types=types, dt=DT, steps=100,
                                 model=model, bonds=bonds, angles=angles, dihedrals=dihedrals,
                                 workers=int(engine[-1]), pressure=True)
            samples = ((f.step, f.pressure_tensor) for f in frames if f.step % 10 == 0)
        errors = np.zeros(7)
        count = 0
        for step, tensor in samples:
            diff = np.abs(np.array([tensor.scalar, *tensor]) - reference[step][3:])
            errors = np.maximum(errors, diff)
            count += 1
        if count != 11 or not np.all(errors < 1e-10):
            raise AssertionError((case, engine, count, errors))
        yield [case, engine, len(x), count, *errors]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        rows = [row for case in ("ideal", "strained-chains") for row in compare(Path(tmp), args.lmp, case)]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("case backend particles samples pressure pxx pyy pzz pxy pxz pyz".split())
        writer.writerows(rows)


if __name__ == "__main__":
    main()
