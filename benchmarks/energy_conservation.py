"""Measure energy excursions over equal physical durations for two timesteps."""

import csv
from math import isfinite
import sys

from matterweave.array_md import periodic_lj
from .lammps_compare import DT, MODEL, system


def main():
    x, v, box, _ = system("fluid", 8, 42)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("particles", "dt", "step", "time", "initial_energy_per_atom",
                     "delta_energy_per_atom", "max_abs_delta_per_atom_so_far"))
    for dt, steps in ((DT, 10_000), (DT / 2, 20_000)):
        peak = 0.
        for frame in periodic_lj(x, v, box, model=MODEL, dt=dt, steps=steps):
            energy = (frame.potential_energy + frame.kinetic_energy) / len(x)
            if not isfinite(energy):
                raise ValueError(f"Nonfinite energy at dt={dt}, step={frame.step}")
            if frame.step == 0:
                initial = energy
            change = energy - initial
            peak = max(peak, abs(change))
            if frame.step % (steps // 100) == 0:
                writer.writerow((len(x), dt, frame.step, dt * frame.step, initial, change, peak))


if __name__ == "__main__":
    main()
