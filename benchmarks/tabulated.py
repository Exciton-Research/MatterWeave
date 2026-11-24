"""Compare tabulated Morse forces and bonded trajectories with LAMMPS."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import TabulatedPair
from matterweave.array_md import periodic_md
from .lammps_compare import DT, compare_frames, lammps_run, system, write_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    args = parser.parse_args()
    radii = np.sqrt(np.linspace(.75**2, 2.5**2, 513))
    exp = np.exp(-2 * (radii - 1.3))
    energies = exp**2 - 2*exp
    energies -= energies[-1]
    forces = 4 * (exp**2 - exp)
    model = TabulatedPair(radii, energies, forces, skin=.3)
    x, v, box, bonds = system("chains", 6, 42)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        with (path/"morse.table").open("w") as f:
            print("MORSE", f"N {len(radii)} RSQ 0.75 2.5", "", sep="\n", file=f)
            for i, (r, e, force) in enumerate(zip(radii, energies, forces), 1):
                print(f"{i} {r:.17g} {e:.17g} {force:.17g}", file=f)
        write_data(path/"system.data", x, v, box, bonds)
        _, thermo = lammps_run(path, args.lmp, bonds, 100, 10, 0, pair_commands=[
            f"pair_style table linear {len(radii)}", "pair_coeff 1 1 morse.table MORSE"])
        for workers in (1, 2):
            frames = periodic_md(x, v, box, model=model, bonds=bonds, dt=DT, steps=100, workers=workers)
            count, errors = compare_frames(path, frames, thermo, len(x), 100, 10)
            print(f"workers={workers} particles={len(x)} frames={count} "
                  f"max_force={errors[2]:.6g} max_total_energy_per_particle={errors[5]:.6g}")


if __name__ == "__main__":
    main()
