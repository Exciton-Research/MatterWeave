# Velocity assignment validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.velocity_assignment \
  --lmp /path/to/lmp --out benchmarks/results/velocity-assignment
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions](../../../docs/velocity-assignment.md).

[results.json](results.json) retains 392 matched transformed source frames,
one separate source audit and fourteen independent checks. Maximum velocity
difference is 1.111e-16. Raw data, decks, screens, before/after position,
velocity and world-spin dumps and native states are retained. Counts cover
transformed frames; initial dumps are separate preservation checks.

Controls cover constant and variable fields, all eight NULL masks, addition,
lattice units, all ramp axis pairs, selected/empty groups, tilted cells,
unwrapped coordinates, two dimensions, points, spheres, ellipsoids and
mixed slots. Fields depend on old velocities to check evaluation before
assignment. Variable fields use physical units under both source unit
settings. Source positions and spin remain unchanged.

Independent checks use 100-digit interpolation, both endpoint orders,
addition and extreme finite bounds, and closed constant/NULL/lattice
assignments. The separate source audit preserves endpoint subtraction
overflow for -1e308 and 1e308; native weighted interpolation stays finite.
Nonfinite source JSON entries are strings; raw output is unchanged.
