"""Compare binary-fluid dynamics for explicit and mixed LJ cross coefficients."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import LennardJonesMixture
from matterweave.array_md import periodic_md
from .lammps_compare import DT, compare_frames, lammps_run, matterweave_time, system, write_data


def initial_state(directory, side):
    x, v, box, _ = system("fluid", side, 42)
    types = np.random.default_rng(41).permutation(np.tile([1, 2], len(x)//2))
    type_masses = np.array([1., 2.])
    write_data(directory/"system.data", x, v, box, None, types=types, type_masses=type_masses)
    return x, v, box, types, type_masses[types-1]


def pair_settings(case):
    rows = [(1, 1, .8, 1., 2.3), (2, 2, 1.4, .88, 2.5)]
    mix = case
    if case == "explicit":
        rows.append((1, 2, .42, 1.06, 2.8))
        mix = "geometric"
    model = LennardJonesMixture(rows, mix=mix, skin=.3)
    commands = ["pair_style lj/cut 2.5", f"pair_modify shift yes tail no mix {mix}"]
    commands.extend("pair_coeff " + " ".join(map(str, row)) for row in rows)
    return model, commands


def accuracy(directory, lmp):
    x, v, box, types, masses = initial_state(directory, 6)
    for case in ("geometric", "arithmetic", "sixthpower", "explicit"):
        model, commands = pair_settings(case)
        _, thermo = lammps_run(directory, lmp, None, 100, 10, 0, pair_commands=commands)
        for workers in (1, 2):
            frames = periodic_md(x, v, box, masses=masses, types=types, model=model,
                                 workers=workers, dt=DT, steps=100)
            samples, errors = compare_frames(directory, frames, thermo, len(x), 100, 10)
            yield case, workers, samples, *errors


def timings(directory, lmp):
    x, v, box, types, masses = initial_state(directory, 16)
    model, commands = pair_settings("explicit")
    warm, steps = 10, 60
    for repeat in range(1, 4):
        if repeat % 2 == 0:
            ref, _ = lammps_run(directory, lmp, None, steps, 0, warm, pair_commands=commands)
        mw = matterweave_time(x, v, box, None, warm, steps, model=model, types=types, masses=masses)
        if repeat % 2:
            ref, _ = lammps_run(directory, lmp, None, steps, 0, warm, pair_commands=commands)
        yield "explicit", len(x), repeat, steps, mw, ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", type=Path, help="also run paired timings and save both tables as CSV")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        results = list(accuracy(directory, args.lmp))
        print("case workers samples max_dx max_dv max_df max_du/N max_dk/N max_de/N")
        for case, workers, samples, *errors in results:
            print(case, workers, samples, *(format(err, ".3e") for err in errors))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out/"accuracy.csv").open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow("case workers samples pos vel force pe_per_atom ke_per_atom total_per_atom".split())
                writer.writerows(results)
            with (args.out/"timing.csv").open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow("case particles repeat steps mw_seconds lmp_seconds".split())
                writer.writerows(timings(directory, args.lmp))


if __name__ == "__main__":
    main()
