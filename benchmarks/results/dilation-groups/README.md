# Selected NPT position remapping

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.dilation_groups --lmp /path/to/lmp --out /tmp/dilation-groups
python3 -m unittest tests.test_dilation_groups -v
```

[results.json](results.json) records 30 comparisons with serial LAMMPS
revision `06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
All five pressure modes use empty, partial and full dilation selections,
constant/ramped targets and three-element chains, for 390 snapshots.
All 30 midpoint continuations are exact.

Maximum absolute differences are 3.38e-14 in positions, 7.78e-16 in
velocities, 1.41e-13 in forces, 7.91e-14 in energy, 2.68e-16 in pressure
and 4.43e-14 in cell entries. Both engines use global temperature/pressure,
MTK off, origin fixedpoint and no flips. Native symmetric shear splitting
retains its documented finite-step difference from source.

Independent tests verify fractional-coordinate preservation for selected
stationary centers and unchanged Cartesian coordinates for omitted centers.
Explicit full selection exactly reproduces the default path. Points,
spheres and ellipsoids continue exactly across ramps and chains from
initial and intermediate checkpoints. Partial selections correctly omit
the ordinary conserved extended-energy claim.
[Equations and scope](../../../docs/dilation-groups.md).
