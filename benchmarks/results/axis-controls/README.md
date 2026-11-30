# Individual selected-axis pressure controls

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.axis_controls --lmp /path/to/lmp --out /tmp/axis-controls
python3 -m unittest tests.test_axis_controls -v
```

[results.json](results.json) records all 14 axis selection/coupling choices
with constant and ramped individual targets/damping, plus two partly periodic
chain/subloop cases. All 30 trajectories match unchanged serial LAMMPS
13 Nov 2026, revision `06428256f980b63d014d81b9ad973a6141976a1b`, with
MTK disabled and origin fixedpoint. All continue exactly from checkpoints.

Maximum absolute differences over the matched runs are 7.55e-15 in positions,
4.40e-14 in force, 1.86e-16 in pressure, and exactly zero in box lengths.
Each case records raw observables and its individual controls. Partial-axis
MTK uses the existing documented native work convention; those equations
are not represented as identical source trajectories.

For both xy and xyz independent controls, with MTK off/on, halving dt from
.004 to .002 to .001 reduces extended-energy drift by approximately four.
The four largest drifts are approximately 3.80e-6, 9.50e-7 and 2.38e-7.
Analytic tests check individual piston masses/kicks and the reference-cell
external work. Point, sphere and ellipsoid tests cover constant/ramped
targets, chains, open inactive z, and exact continuation from both step
zero and an intermediate frame. Invalid coupled targets/damping are rejected.
[Equations and persistence](../../../docs/axis-controls.md).
