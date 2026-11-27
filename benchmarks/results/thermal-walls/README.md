# Native thermal wall validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.thermal_walls \
  --lmp /path/to/lmp --out /tmp/thermal-walls
python3 -m unittest tests.test_thermal_walls -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with EXTRA-FIX enabled.
[results.json](results.json) records eight 30,000-particle scattering
cases (240,000 collisions per engine), 42 deterministic trajectories
with 294 snapshots, and 45 exact native continuations. Each distribution
case contains three masses (1,2,4), with a moving tangential conveyor and
either lower or upper z reflection. Kernels are diffuse, Maxwell .35,
CLL (.2,.6,.8) and CLL (1.5,1.7,.8).

Independent native and source streams are compared with analytic
conditional tangential means and all three second moments. Sampling
errors use the exact fourth moments, including Maxwell's shared mixture
and CLL's Rice normal distribution. The largest discrepancy is 2.361
standard errors. The committed result includes all mass-resolved moments;
there is no per-seed random trajectory comparison.

Deterministic accommodation limits (Maxwell zero, CLL zero, and CLL
tangential two/normal zero) cover all six faces, NVE/NVT and transverse
xy NPT. No source corrections are applied.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 4.45e-15 |
| Velocities | 1.14e-12 |
| Forces | 6.67e-16 |
| Potential energy | 5.56e-16 |
| Kinetic energy | 1.29e-12 |
| Pressure tensor | 2.53e-15 |
| Box lengths | 0 (identical) |

The three additional native continuations each contain 32 particles and
101 snapshots, with checkpoints before future random collisions. Tests
cover conditional variance, Maxwell's shared Bernoulli decision,
equilibrium flux invariance, mass scaling, zero-temperature limits,
collision backtracking, identity/order/selection independence, all three
particle kinds and exact ensemble/protocol continuation after deleting
the input file. [Equations and source conventions](../../../docs/thermal-walls.md)
record the CLL spelling/range differences and reference RNG distinction.

All 480 source and installed-wheel tests pass; the standard-library run
passes with 212 NumPy-dependent skips. The previous 42-case hard reflection
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
