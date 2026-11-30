# Snapshot momentum correction validation archive

Reproduce with NumPy and serial LAMMPS containing ASPHERE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.momentum \
  --lmp /path/to/lmp --out benchmarks/results/momentum
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source differences](../../../docs/momentum.md).

[results.json](results.json) retains 1152 matched controls, 2304 source
before/after frames, four separate source audits, 36 independent checks
and twelve exact native continuations. Each source fix performs one
correction at the end of a step without an integrator. Positions remain
fixed, and finite-particle spin dumps are verified unchanged. Raw data,
decks, screens, velocity/spin dumps and native correction diagnostics remain
available. The largest matched velocity difference is 1.586e-15; the
largest independent absolute projection difference is 1.388e-17.

Controls cover every linear mask, both angular and rescale choices,
all/partial/single groups, unequal masses, skew/unwrapped coordinates and
point/sphere/ellipsoid/mixed particles. Native empty groups are a defined
no-op; static empty source fix groups are rejected and are not finite
comparison controls.

Three nearly linear source audits vary length units, retaining the same
physical angular velocity. The source determinant branch drops the x
mode at scales 0.1 and 1, and retains it at 10. Native uses a consistent
relative inertia tolerance. Closed predictions of the source corrected
velocities agree within 4.45e-16. A fourth audit uses finite old/new kinetic
energies near 2e300/1e-300; source's ratio overflows and produces nonfinite
velocities, while native obtains a finite 1.41421356e300 factor and restores
energy. A binary-exact box and integer positions isolate this arithmetic
from coordinate remapping roundoff. Nonfinite raw dumps are untouched;
JSON representations encode those entries as strings.

Independent checks use a literal 100-digit full-rank inertia inverse,
momentum projection and rescaling. A large exactly removable rotor retains
small independent thermal rows and checks the rescale factor against a
100-digit square root of the actual stored energies. Three exact mixed-
velocity checks verify the shared centering in momentum, global kinetic
analysis and spatial profiles. Projection momentum residuals allow floating
roundoff, and actual stored-input velocities are independently checked.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories produce identical
corrected snapshots and diagnostics after midpoint continuation. These
checks apply snapshot corrections to saved frames; they do not install
momentum correction as part of the integrated trajectory.
