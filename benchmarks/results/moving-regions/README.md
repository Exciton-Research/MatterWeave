# Rigid region motion and work validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.moving_regions \
  --lmp /path/to/lmp --out /tmp/moving-regions
python3 -m unittest tests.test_moving_regions -v
```

Unmodified serial LAMMPS 13 Nov 2026 is revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records 441 cases, 2331 snapshots and 315
exact checkpoint continuations. Seven primitive/open geometries exercise
linear translation, rotation and sinusoidal shaking with six analytic
radial laws. Noncolloid NVE/NVT/coupled xy NPT trajectories compare the
same step-driven pose in both engines.

| Observable | Maximum matched/corrected difference (reduced units) |
| --- | ---: |
| Positions | 7.11e-15 |
| Velocities | 5.43e-13 |
| Forces | 2.69e-14 |
| Potential energy | 1.84e-14 |
| Kinetic energy | 2.32e-13 |
| Pressure tensor | 1.15e-16 |
| Box lengths | 0 (identical) |

Source region/colloid static comparisons retain their raw discrepancies
and closed-form corrections; no colloid trajectory match is inferred
from them. Cone caps are open, avoiding the source y-cap defect.
Partial-axis MTK is off and independent thermo computes measure completed
velocities. Source region transforms rotate around the specified origin
and then translate, with the same global step formulas as native motion.

An independent fixed-cell NVE work test scales the step-rate parameters
by dt to hold physical speed/angular speed fixed. It integrates native
dU/dstep with the trapezoidal rule and subtracts that actuator work
from particle energy change. Timesteps .004, .002, .001 give maximum
errors 3.24911e-8, 8.12278e-9, 2.03069e-9, with refinement factors
4.0000030 and 4.0000001. No thermostat or cell-work term enters this check.

Tests check known plane poses, original axis/phase parameters, Cartesian
and nine cell-work derivatives, explicit clock derivatives by phase
perturbation, scalar step propagation, point/sphere/ellipsoid ensembles,
triclinic checkpoint continuation and a deleted-input protocol whose dt
changes between stages. Step phase is preserved; physical speed changes
with dt unless the prescribed step law accounts for it.

All 467 source and installed-wheel tests pass. Standard-library validation
passes with 207 NumPy-dependent skips. The prior 363-case open-region
benchmark retains identical JSON bytes; eleven historical checkpoint
formats and 63 pressure archives remain exact. Parent source checks pass;
full documentation checking remains blocked by missing Doxygen.
