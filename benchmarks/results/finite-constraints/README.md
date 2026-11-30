# Center-constrained finite particles

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.finite_constraints --lmp /path/to/lmp --out /tmp/finite-constraints
python3 -m unittest tests.test_finite_constraints -v
```

[results.json](results.json) contains 18 source controls, 558 frames,
six native refinements and an independent constrained center/orientation
minimum. The unchanged serial source is revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with RIGID and ASPHERE.
Controls cover free sphere/ellipsoid/mixed rotation, GB and RE2 forces,
NVE and full-body NVT, at timesteps `.0002,.0001` and duration `.004`.
Source uses hybrid ellipsoid/bond storage and ordinary RATTLE.

Maximum position/velocity differences are 1.56e-14/4.72e-15; torque
difference is 4.02e-15 and same-state torque difference 7.63e-21. Distances
remain within 4.45e-16 of two. Source constraint impulse forces differ
from native continuous reactions by up to 7.93e-7, and pressures by
1.59e-9. Those differences are recorded; they include finite-step
conventions and roundoff amplified by the source impulse estimate.

Six native NVE/NVT refinements use duration `.04`, timesteps
`.002,.001,.0005`, and pair amplitudes scaled by 1000, embedded explicitly
in each result. This makes integration drift measurable above roundoff;
halving timestep reduces drift by four. All 24 continuations are exact.
The independent constrained charged-dimer/body-dipole minimum reaches
energy `-2.2` within 4.45e-16 and distance two, with projected force norm
9.68e-9. [Equations and scope](../../../docs/finite-constraints.md).
