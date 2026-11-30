# Per-particle torque-replacement validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.torque_override \
  --lmp /path/to/lmp --out benchmarks/results/torque-override
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source references](../../../docs/torque-override.md).

[results.json](results.json) retains 1050 matched controls, 3780 source
frames, three separate audits, 38 independent checks and twelve exact
native continuations. Largest source error divided by max(1,abs(native))
is 1.986e-15. The matrix covers sphere/body/mixed owners,
orthogonal/skew/unwrapped geometry, whole/subset/empty finite groups,
preserved/zero/mixed/equal-expression/particle-expression components,
constant baseline torques, later additive torques and moving regions.
Two hundred forty NVE trajectories contain nine frames each. Inputs,
data, full-precision dumps/screens, source original-torque vectors and
native before/after/power diagnostics remain per control.

Thirty-six independent 100-digit constant/ramped spin and mechanical-power
checks cover preserved/replaced component masks. A closed mass-2, radius-.5
sphere starts at omega=(.1,.2,.3). A baseline (.1,.2,.3) followed by override
(None,0,.1) gives omega=(.6,.2,.8) at time one within accumulated rounding.
A separate zero-torque check retains preexisting spin exactly; torque
replacement does not itself halt rotation.

Separate audits retain source evaluation of a singular particle field
outside its region, source acceptance of a nonzero hybrid point torque,
and an overflowing source original-torque sum whose final mathematical
sum is zero. Native evaluates active owners only, rejects intrinsic point
torque and sums the original diagnostic exactly through cancellation.
Raw source nonfinite totals remain in screens and are strings in JSON.

Twelve sphere/body/mixed NVE/NVT/NPT/Langevin trajectories reproduce
positions, velocities, forces, spin/angular momenta, quaternions, torques
and pressure exactly after native checkpoint continuation. Fields,
selection, model order and cached integration torque are embedded. These
are native continuation claims; source comparisons use sphere spin and
body angular momenta, without claiming equal quaternion trajectories
between distinct rotation integrators. Unit checks additionally cover
JSON forms, source deletion and staged continuation, no-op point
continuation, bounded inputs and unrequested unrepresentable diagnostics.
Accelerated variants, RESPA and damped minimizers were not executed.
