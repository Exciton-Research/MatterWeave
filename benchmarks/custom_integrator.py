"""Verify custom velocity Verlet against a harmonic solution and LAMMPS."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.custom_integrator import velocity_verlet
from matterweave.array_md import periodic_md, periodic_lj
from .lammps_compare import DT, MODEL, compare_frames, lammps_run, system, write_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"harmonic.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dt", "time", "position_error", "velocity_error"])
        for dt in (.02, .01, .005):
            def trap(x, box):
                return .5*(x*x).sum(), -x
            for frame in periodic_md([[1., 0., 0.]], [[0., 0., 0.]], (8.,)*3,
                                     integrator=velocity_verlet(), dt=dt, steps=round(1/dt),
                                     extra_potentials={"trap-k1": trap}):
                pass
            errors = abs(frame.positions[0, 0]-np.cos(1)), abs(frame.velocities[0, 0]+np.sin(1))
            assert max(errors) < dt*dt
            writer.writerow([dt, 1., *errors])
    with TemporaryDirectory() as tmp, (args.out/"lammps.csv").open("w") as stream:
        directory = Path(tmp)
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("system particles seed samples pos vel force pe_per_atom ke_per_atom total_per_atom".split())
        for kind in ("fluid", "chains"):
            x, v, box, bonds = system(kind, 5, 42)
            write_data(directory/"system.data", x, v, box, bonds)
            _, thermo = lammps_run(directory, args.lmp, bonds, 100, 10, 0)
            frames = periodic_lj(x, v, box, bonds=bonds, model=MODEL, dt=DT, steps=100,
                                 integrator=velocity_verlet())
            count, errors = compare_frames(directory, frames, thermo, len(x), 100, 10)
            writer.writerow([kind, len(x), 42, count, *errors])


if __name__ == "__main__":
    main()
