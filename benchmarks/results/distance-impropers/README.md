# Distance improper validation

Reproduce from MatterWeave with NumPy and a serial LAMMPS executable
containing EXTRA-MOLECULE and YAFF:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 benchmarks/distance_impropers.py --lmp /path/to/lmp \
  --out /tmp/distance-impropers
```

Reference: LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`. No source changes.
[results.json](results.json) records Python/NumPy versions, all controls,
analytic height checks, refinements, exact restarts and the source ordering
audit. Each source directory contains a portable input, physical data,
dump, extracted thermo and a checkpoint from its matched trajectory.

The 41 controls and 861 frames cover distance quadratic/quartic laws,
negative quadratic coefficients, three squared-distance targets, typed
terms, all six plane permutations, orthogonal/triclinic/partly periodic/open
cells and matched NVE/NVT/NPT. Thermal controls use full 3N temperature;
pressure controls use MTK off and a fixed origin. Coefficients retain their
original units with no angle conversion or target squaring.

| Quantity | Maximum absolute source difference |
| --- | ---: |
| Position | 4.89e-15 |
| Velocity | 1.15e-16 |
| Force | 1.36e-14 |
| Potential energy | 5.56e-15 |
| Pressure tensor | 2.52e-17 |

Independent geometric energies differ by at most `6.11e-16` across all
matched frames. Fifteen signed-height analytic energies, center forces
and diagonal cell-work checks agree within `4.45e-16`. Two timestep
refinements reduce energy drift by factors `4.000001..4.000027`.
All 41 source-control and 24 additional point/sphere/body
NVE/NVT/NPT/Langevin checkpoint continuations are exact.

The pinned sqdistharm manual describes the fourth atom as center, but the
unchanged source computes the distance of the first atom from the plane
of the other three. The identical-coordinate audit retains a raw source
energy `0.001120000000000005`, independent first-center energy
`0.0011200000000000049` and independent fourth-center energy
`0.13552000000000006`. Native input and data imports preserve the actual
first-center ordering. The source resides in YAFF, rather than the
MOLECULE package listed by the pinned manual.

See [geometry, order and derivative conventions](../../../docs/distance-impropers.md).
