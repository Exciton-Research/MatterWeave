"""Check bonded LJ weights against LAMMPS for a folded chain and a binary polymer fluid."""

import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import HarmonicBonds, LennardJones, SpecialBonds
from matterweave.array_md import periodic_md
from .lammps_compare import DT, compare_frames, lammps_run, matterweave_time, write_data
from .mixture import pair_settings


def setup(directory, side):
    sites = np.array(list(product(range(side), repeat=3)))
    folded = np.array([[0, 0, 0], [1.25, 0, 0], [1.25, 1.25, 0], [0, 1.25, 0]])
    x = (2.85*sites[:, None] + folded + .5).reshape(-1, 3)
    box = np.full(3, max(8., side*2.85))
    rng = np.random.default_rng(42)
    v = rng.normal(0., .3, x.shape)
    bonds = HarmonicBonds([(i, i+1) for i in range(len(x)) if i % 4 != 3], 30., 1.25)
    if side == 1:
        types = np.ones(len(x), dtype=int)
        masses = np.array([1.])
        model, commands = LennardJones(skin=.3), None
        weights = (0., 0., .5)
    else:
        x += rng.uniform(-.02, .02, x.shape)
        types = np.tile([1, 2, 1, 2], len(sites))
        masses = np.array([1., 2.])
        model, commands = pair_settings("explicit")
        weights = (.2, .6, .85)
    write_data(directory/"system.data", x, v, box, bonds, types=types, type_masses=masses)
    model = replace(model, special_bonds=SpecialBonds(bonds.bonds, lj=weights))
    options = dict(bonds=bonds, model=model, types=types, masses=masses[types-1])
    return x, v, box, options, dict(pair_commands=commands, special_lj=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        with (args.out/"accuracy.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("particles workers samples pos vel force pe_per_atom ke_per_atom total_per_atom".split())
            for side in (1, 3):
                x, v, box, options, reference = setup(directory, side)
                _, thermo = lammps_run(directory, args.lmp, options["bonds"], 100, 10, 0, **reference)
                for workers in (1, 2):
                    frames = periodic_md(x, v, box, workers=workers, steps=100, dt=DT, **options)
                    samples, errors = compare_frames(directory, frames, thermo, len(x), 100, 10)
                    writer.writerow([len(x), workers, samples, *errors])

        x, v, box, options, reference = setup(directory, 8)
        with (args.out/"timing.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("particles repeat steps mw_seconds lmp_seconds".split())
            for repeat in (1, 2, 3):
                if repeat == 2:
                    ref, _ = lammps_run(directory, args.lmp, options["bonds"], 60, 0, 10, **reference)
                mw = matterweave_time(x, v, box, warm=10, steps=60, **options)
                if repeat != 2:
                    ref, _ = lammps_run(directory, args.lmp, options["bonds"], 60, 0, 10, **reference)
                writer.writerow([len(x), repeat, 60, mw, ref])


if __name__ == "__main__":
    main()
