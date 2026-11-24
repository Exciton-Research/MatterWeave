"""Check drag trajectories and finite-temperature Langevin statistics against LAMMPS."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Langevin
from matterweave.array_md import periodic_md
from .lammps_compare import DT, MODEL, compare_frames, lammps_run, system, write_data


def check_drag(path, lmp):
    x, v, box, bonds = system("chains", 6, 42)
    write_data(path/"system.data", x, v, box, bonds)
    _, thermo = lammps_run(path, lmp, bonds, 100, 10, 0,
                           fix_commands=["fix bath all langevin 0 0 0.1 35273"])
    frames = periodic_md(x, v, box, bonds=bonds, model=MODEL, thermostat=Langevin(0., .1, 35273),
                         dt=DT, steps=100)
    count, errors = compare_frames(path, frames, thermo, len(x), 100, 10)
    print(f"drag: frames={count} max_position={errors[0]:.6g} max_velocity={errors[1]:.6g} "
          f"max_force={errors[2]:.6g} max_total_energy_per_particle={errors[5]:.6g}")


def check_temperature(path, lmp):
    x, v, box, _ = system("fluid", 16, 42)
    v.fill(0.)
    write_data(path/"system.data", x, v, box, None)
    steps = 500
    lammps_run(path, lmp, None, steps, steps, 0,
               pair_commands=["pair_style zero 1.0", "pair_coeff * *"],
               fix_commands=["fix bath all langevin 1.25 1.25 0.05 35273"])
    lines = (path/"dump").read_text().splitlines()
    if len(lines) != 2*(len(x)+9) or int(lines[len(x)+10]) != steps:
        raise ValueError("incomplete ideal-gas trajectory")
    reference = np.loadtxt(lines[-len(x):], usecols=(4, 5, 6))
    for frame in periodic_md(x, v, box, thermostat=Langevin(1.25, .05, 35273), dt=DT, steps=steps):
        pass
    for name, velocity in (("MatterWeave", frame.velocities), ("LAMMPS", reference)):
        temperature = np.mean(velocity**2)
        centered = velocity - velocity.mean()
        kurtosis = np.mean(centered**4) / np.mean(centered**2)**2
        # For independent Gaussian components, the sampling errors of the mean
        # square and kurtosis are T*sqrt(2/n) and approximately sqrt(24/n).
        n = velocity.size
        assert abs(temperature-1.25) < 5*1.25*np.sqrt(2/n)
        assert abs(kurtosis-3) < 5*np.sqrt(24/n)
        print(f"{name}: particles={len(x)} T={temperature:.6f} velocity_kurtosis={kurtosis:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        check_drag(path, args.lmp)
        check_temperature(path, args.lmp)


if __name__ == "__main__":
    main()
