"""Measure energy excursions over equal physical durations for two timesteps."""

import csv
import argparse
from dataclasses import replace
from math import isfinite
import sys

from matterweave.array_md import periodic_lj
from .lammps_compare import DT, MODEL, system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side', type=int, default=8)
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--cutoff-mode', choices=('energy_shift', 'force_shift'), default='energy_shift')
    args = parser.parse_args()
    if args.side < 4 or not isfinite(args.duration) or args.duration < DT:
        parser.error('use at least four sites per axis and a duration of at least 0.002')
    x, v, box, _ = system("fluid", args.side, 42)
    model = replace(MODEL, cutoff_mode=args.cutoff_mode)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("particles", "dt", "step", "time", "initial_energy_per_atom",
                     "delta_energy_per_atom", "max_abs_delta_per_atom_so_far"))
    for dt in (DT, DT/2):
        steps = round(args.duration/dt)
        peak = 0.
        for frame in periodic_lj(x, v, box, model=model, dt=dt, steps=steps):
            energy = (frame.potential_energy + frame.kinetic_energy) / len(x)
            if not isfinite(energy):
                raise ValueError(f"Nonfinite energy at dt={dt}, step={frame.step}")
            if frame.step == 0:
                initial = energy
            change = energy - initial
            peak = max(peak, abs(change))
            if frame.step % max(1, steps // 100) == 0 or frame.step == steps:
                writer.writerow((len(x), dt, frame.step, dt * frame.step, initial, change, peak))


if __name__ == "__main__":
    main()
