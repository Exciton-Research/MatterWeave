# Sphere rotational-drag validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.sphere_rotational_drag \
  --lmp /path/to/lmp --out benchmarks/results/sphere-rotational-drag
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/sphere-rotational-drag.md).

[results.json](results.json) retains 480 matched controls and 1800 source
frames, four separate audits, thirty-nine independent checks and twelve
exact native scaling-mode/ensemble continuations. Largest source error
divided by max(1,abs(native)) is 5.552e-16 across torques, angular velocities,
positions and potential-energy entries. Inputs, data, full-precision source
dumps/screens and native torque/spin/power records remain available.

The matrix covers orthogonal/skew/unwrapped geometry, whole/subset/empty
groups, signed/zero gamma, no/type/constant/radius/spatial-step scaling and
composition with prescribed intrinsic torque. Per-owner masses/radii are
preserved while source types are reassigned to distinct matched types.
The 120 damped/driven trajectories contain nine frames each. Integration
torque is compared at its cached intermediate-spin force stage; current
snapshot dissipation power is recorded separately.

Thirty-six random spin/power cases match 100-digit discrete dynamics,
using omega_n=(1-c/2)**2*(1-c)**(n-1)*omega0 for c=lambda*dt/I. A changing
step coefficient also matches its exact discrete product within 1.111e-16.
Continuous exponential-decay errors at dt .01/.005/.0025 are 7.565e-4,
3.787e-4 and 1.895e-4, showing the source-compatible first-order limit.
A central energy derivative agrees with removed power .1 within 1.001e-13;
this derivative error is separate from the 100-digit discrete checks.

Two range audits retain source gamma*scale overflow and underflow before
multiplication by angular velocity. Native dimensional torque and power
remain finite. Two setup audits retain source evaluating a singular scale
at zero gamma (native returns an inactive zero torque), and source repeated
type-scale rows keeping the last value (native rejects duplicate rows).
Nonfinite range-audit torques remain in raw source dumps; native JSON
contains finite torque/power diagnostics.

Twelve no/type/radius-field NVE/NVT/NPT/Langevin runs reproduce positions,
velocities, spin, cached torques and pressure after binary continuation.
The dissipative model reports no conservative extended energy. Scales,
parameters and selection are embedded. Additional unit checks cover
serial/NumPy spin agreement, staged protocols and deleted source JSON.
Source accelerated variants and RESPA levels were not executed.
