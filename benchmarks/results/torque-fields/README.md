# Intrinsic torque expression-field validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.torque_fields \
  --lmp /path/to/lmp --out benchmarks/results/torque-fields
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/torque-fields.md).

[results.json](results.json) retains 930 matched controls and 2700 source
frames, one separate audit, thirty-eight independent checks and twelve
exact native finite-shape ensemble continuations. Largest source error
divided by max(1,abs(native)) is 1.986e-15 across torque, sphere angular
velocity, body angular momentum, positions and source original-torque
reports. Inputs, data, full-precision dumps/screens and native records
remain available.

The matrix covers spheres/bodies/mixed body-point systems, orthogonal/skew
and unwrapped geometry, whole-finite/subset/empty groups, no/block/moving
regions and intervals one/three. Five field patterns exercise all-equal
step functions, spatial functions, ID/type/mass/velocity fields, unwrapped
positions and mixed constant/equal/atom components. A second constant torque
makes source original-torque output distinct from the added field. The
120 driven trajectories contain nine frames each. Body orientations are
not compared across rotational integrators; native spin/orientation restart
and separate analytic checks cover their own behavior.

Native zero-based id maps to source id-1 for the contiguous fixtures.
Unwrapped source fields use compute property/atom xu yu zu. The first
unwrapped control retains direct-xu-in.run/screen.txt from an earlier
rejected direct variable-keyword setup; that setup is excluded from
statistics. Source input parameters use the same explicit .01 coefficient
as native named drive. Source type reassignment gives matched distinct
particle types while preserving current per-owner masses.

Thirty-six random ramp/spatial sphere spin evolutions agree with 100-digit
angular-acceleration integrals within 2.887e-15 absolute error, with bounds
from repeated spin rounding. A continuous cosine torque at dt .01/.005/
.0025 approaches its closed spin solution with errors 3.695e-7, 9.236e-8
and 2.309e-8, showing second-order convergence. A dyadic spatial field has
final angular velocity .375 exactly after unit physical time.

The separate audit retains source evaluation of drive/x for a candidate
at x=0 outside the selected torque region. Source rejects division by zero
before region filtering. Native evaluates only active region owners and
returns finite torques with zero contribution on the excluded owner.
Constant-field point-slot and open-region differences remain in the
[constant archive](../intrinsic-torque/README.md).

Twelve sphere/body/mixed NVE/NVT/NPT/Langevin runs reproduce positions,
velocities, spin/orientations, torque, pressure and reported extended
energy after exact continuation. Fields, named parameters, region and
schedule are embedded and reconstructed; native arithmetic does not execute
input code. Separate unit checks cover parser/work bounds, zero-valued
point expressions, staged protocols, deleted source JSON and optional
charge input. Accelerated variants and RESPA levels were not executed.
