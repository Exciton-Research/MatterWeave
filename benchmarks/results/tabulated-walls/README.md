# Native user wall table validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.tabulated_walls \
  --lmp /path/to/lmp --out /tmp/tabulated-walls
python3 -m unittest tests.test_wall_tables -v
```

The unmodified serial reference is LAMMPS 13 Nov 2026 at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records 116 cases, 188 snapshots and 12
exact checkpoint continuations. Nonuniform cubic and Morse tables cover
both reference modes, 9/27-point lookup grids, interior/outer cutoffs,
six faces, selected particles, periodic override and NVE/NVT/coupled xy NPT.
Cubic tables supply analytic endpoint force derivatives; Morse tables
exercise the inferred one-sided derivatives. Thermo uses independent
computes for completed velocities; selected-axis MTK is off to match the
reference equations.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 2.67e-15 |
| Velocities | 1.05e-12 |
| Forces | 1.78e-15 |
| Potential energy | 2.67e-15 |
| Kinetic energy | 8.93e-13 |
| Pressure tensor | 1.47e-15 |
| Box lengths | 0 (identical) |

Compatibility modes reproduce independently interpolated energy and
force, the two-stage clamped splines and the linear cutoff-energy offset,
including its possible energy jump for spline lookup at an interior
cutoff. These modes are not claimed to conserve wall work.

The native Hermite default differentiates a single energy polynomial.
Refining a Morse table from 17 to 33 to 65 samples reduces maximum energy
error 7.39e-5, 5.07e-6, 3.32e-7 (ratios 14.59, 15.25), and force error
1.60e-3, 2.18e-4, 2.84e-5 (ratios 7.35, 7.67). Independent five-point
derivatives give maximum force/gradient difference 4.93e-12 for Hermite;
the separately interpolated reference modes give .3771 (linear) and
.0673 (spline) on the same nonlinear input.

Tests include an 80-digit cubic oracle, stable energy/force-shift limits
within 1e-15 of the cutoff, quadratic spline/offset results, nine cell
work derivatives, invalid files, scalar/array composition, pressure
continuation and a protocol restarted after both input files are deleted.

All 439 source and installed-wheel tests pass. The standard-library run
passes with 199 NumPy-dependent skips. Eleven historical checkpoint
formats continue exactly; 63 pressure archives (252 snapshots) retain the
same SHA-256 digest. Parent source style checks pass; the full parent
documentation check remains blocked by absent Doxygen.
