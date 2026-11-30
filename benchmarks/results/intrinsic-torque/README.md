# Constant intrinsic-torque validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.intrinsic_torque \
  --lmp /path/to/lmp --out benchmarks/results/intrinsic-torque
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. The local reference includes GRANULAR and EXTRA-FIX. See
[definitions and references](../../../docs/intrinsic-torque.md).

[results.json](results.json) retains 1488 matched controls and 4320 source
frames, two separate audits, thirty-nine independent checks and twelve
exact native driven ensemble continuations. Largest source error divided
by max(1,abs(native)) is 1.986e-15 across torque, sphere angular velocity,
body angular momentum, positions and source original-torque totals.
Inputs, data, full-precision dumps/screens and native records remain available.

The matrix covers spheres/bodies/mixed body-point systems, orthogonal/skew
and unwrapped geometry, whole-finite/subset/empty groups, no/block/sphere/
moving regions, intervals one/three, zero/axis/general signed torques and
composition with a second torque. The 192 driven trajectories contain nine
frames each. Mixed-source systems use separate nve/asphere and point nve
integrators. Body orientations are not compared across different rotational
integrators; native orientation has an independent analytic check.

Source global fix output reports torque present before that fix changes
it. Baseline torques make this distinction observable. It retains the
last original total on inactive steps, which is checked separately while
applied per-particle torque is zero there. Native total_torque reports
its currently applied contribution, not the source's original total.

Thirty-six random sphere spin evolutions match 100-digit angular
acceleration within 2.443e-15 absolute error, with stored per-case bounds
from repeated angular-velocity rounding. A closed spherical body under
constant world z torque has angle .45 and final angular momentum .14;
its quaternion matches within 2.776e-16. Six steps with every=3 and endpoint
half kicks give angular velocity .01 exactly. A moving-region entry at
step three followed through step nine gives .0125 exactly.

Separate audits retain an open source block matching all owners through
its open-surface path while native selection uses physical volume, and
source storing a nonzero intrinsic torque on a point slot while native
rejects that active configuration. The latter audit uses allocated torque
storage in a mixed ellipsoid-style source system.

Twelve sphere/body/mixed NVE/NVT/NPT/Langevin runs reproduce positions,
velocities, spin/orientations, torques, pressure and reported extended
energy exactly after binary continuation. The region and every schedule
are embedded and use the restored global step. External torque work is
not asserted to conserve extended energy. Additional unit checks cover
staged protocols and deleted source JSON. Constant torques are covered
here; variable fields and RESPA levels are outside this archive.
