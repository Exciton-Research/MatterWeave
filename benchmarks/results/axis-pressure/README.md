# Selected-axis and coupled native pressure validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.axis_pressure --lmp /path/to/lmp \
  --out /tmp/axis-pressure
python3 -m unittest tests.test_axis_npt -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records all 30 thirteen-frame trajectories,
390 completed snapshots and 30 exact checkpoint continuations.
Every valid selection/coupling combination is exercised with MTK off/on.
Two additional partially periodic cases include chains and subloops.

Twenty-one trajectories have matching equations: MTK disabled, or all
three axes controlled. Their maximum absolute differences in reduced units
are:

| Observable | Maximum error |
| --- | ---: |
| Positions | 8.00e-15 |
| Velocities | 8.33e-16 |
| Forces | 4.53e-14 |
| Potential energy | 4.36e-14 |
| Kinetic energy | 1.12e-15 |
| Pressure tensor | 1.55e-16 |
| Box lengths | 0 (identical) |

The reference barostat uses separate temperature/pressure computes from
thermo output. A pressure compute reused by the piston can cache its
intermediate kinetic tensor before the last thermostat half-step;
independent thermo computes measure the completed frame. The helper
option defaults off so older comparison scripts retain their behavior.

Nine partial-axis MTK cases intentionally differ: native piston work
uses total translational kinetic moment divided by `3*N`, with the same
rate-trace denominator in velocity scaling. The source uses selected
kinetic components and `n_active*N` for the two terms. Raw errors for
these trajectories are retained, reaching `4.66e-8` in box lengths and
`2.57e-7` in velocities over the short runs. Same-state forces still
agree within `1.56e-15`. These are integration-convention differences,
not force-law agreement inferred from divergent positions.

The native continuous MTK work cancels between particle and piston
energies for any selected axes. Independent ideal-gas convergence tests
use strongly anisotropic velocities and x-only, coupled xy and coupled
xy-plus-z controls. Halving timesteps `.004`, `.002`, `.001` reduces
extended-energy error by factors approximately `4.0000` in every case.
The finest errors are `6.72e-7` to `7.69e-7` in reduced energy units.
These checks validate the stated work convention; the short trajectories
are not equilibrium-distribution or material-stability measurements.

Unit tests check the analytic piston kick/scaling, all 14 selection and
coupling combinations with plain/chained thermostats, fixed inactive
lengths, coupled length ratios and rate equality, invalid saved rates,
exact equality with the existing full-axis anisotropic mode, open widths
smaller than a pair cutoff, partially periodic sphere/ellipsoid dynamics,
body rotations and exact continuation, staged changes in controlled axes
and target ramps. Input cells containing NumPy numbers are normalized
consistently with checkpoint-restored cells.

All 422 source and installed-wheel tests pass. The minimal-dependency
suite passes with 190 array-dependent skips. All 63 archived pressure
checkpoints (252 snapshots) retain the same continuation hash, and eleven
older checkpoint formats continue exactly. Parent source checks pass;
documentation checks cannot complete because Doxygen is absent.
[Equations, work convention, API and remaining scope](../../../docs/axis-pressure.md).
