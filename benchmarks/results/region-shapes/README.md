# Cone, prism and ellipsoid validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.region_shapes \
  --lmp /path/to/lmp --out /tmp/region-shapes
python3 -m unittest tests.test_region_shapes tests.test_region_walls -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records 225 cases and 855 snapshots:
219 matched/corrected cases, six uncorrected apex diagnostics and
105 exact checkpoint continuations. Cases cover both sides of cones
on every axis, frustum caps/apices, tilted prism edges/corners, ellipsoid
axis permutations and the sphere limit. All six analytic radial laws
are exercised. Noncolloid trajectories include NVE/NVT/coupled xy NPT.

| Observable | Maximum matched/corrected difference (reduced units) |
| --- | ---: |
| Positions | 8.00e-15 |
| Velocities | 5.43e-13 |
| Forces | 1.45e-12 |
| Potential energy | 6.00e-14 |
| Kinetic energy | 2.32e-13 |
| Pressure tensor | 2.82e-16 |
| Box lengths | 0 (identical) |

Two known corrections are kept distinct from the raw observations:

- Region/colloid force, attraction sign and cutoff-offset differences use
  the closed-form static corrections documented in the
  [earlier region benchmark](../region-walls/README.md).
- Interior y-cone caps use z force/displacement in the source. Static cap
  comparisons move that component/traction from z to y; energy needs no
  correction. Source trajectories have inactive caps. No trajectory
  agreement across that erroneous force is claimed.

Raw discrepancies in these 219 cases reach .06311 in energy, 1.0343 in
force and .0016302 in pressure. Every raw value is retained.

Six additional zero-radius cone apex cases are **diagnostics**, excluded
from the matched/corrected maxima. The source divides by the zero cap
segment length, lets the NaN replace the valid nearest apex and omits
its contact. Their raw force differences reach 1.0775 and energy
differences .7750. No correction is applied. Native apex forces and
energy derivatives are independently checked against the point geometry.

Independent oracles include an 80-digit ellipsoid multiplier solve,
near-axis interior points down to 1e-200, explicit medial/pole cases,
convex-prism projection feasibility and optimality, sphere/cylinder/block
limits, all Cartesian and nine cell-work derivatives, and exact triclinic
restart for each new primitive. Table/formula radial laws also pass
derivative checks on both sides of every primitive.

All 457 source and installed-wheel tests pass. The standard-library run
passes with 204 NumPy-dependent skips. The previous 158-case/530-snapshot
region benchmark retains identical JSON bytes. Eleven historical
checkpoint formats and 63 archived pressure continuations remain exact.
Parent source checks pass; full documentation checking remains blocked
by absent Doxygen.
