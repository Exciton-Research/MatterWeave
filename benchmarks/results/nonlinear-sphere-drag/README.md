# Nonlinear moving-fluid sphere-drag validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.nonlinear_sphere_drag \
  --lmp /path/to/lmp --out benchmarks/results/nonlinear-sphere-drag
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/nonlinear-sphere-drag.md).

[results.json](results.json) retains 378 matched controls and 1092 source
frames, three separate audits, forty independent checks and twelve exact
native fluid-frame/ensemble continuations. Largest source error divided
by max(1,abs(native)) is 5.602e-16 across force, energy, default virial,
positions and velocities. Inputs, data, full-precision dumps/screens and
native force/relative-power/Reynolds records remain available.

The matrix covers orthogonal/skew/unwrapped geometry, whole/subset/empty
groups, three density/viscosity pairs, three speed scales, resting/moving
fluid, no-slip states and composition with shifted LJ plus constant force.
Forty-eight driven/damped trajectories contain nine frames each. Intrinsic
sphere spin is not damped by the center force. Source and native use the
same radius-based Reynolds relation and uncut .687 correlation.

Thirty-six random 100-digit force/Reynolds/relative-power cases agree within
4.542e-16 scaled error. The low-Re Stokes force is exactly -3*pi in the
closed unit-slip case. A moving-fluid nonlinear velocity approaches its
closed continuous solution at dt .001/.0005/.00025 with errors 1.293e-5,
6.476e-6 and 3.242e-6, showing the source-compatible first-order limit.
No slip gives zero force and relative dissipation exactly. A stationary
particle in moving fluid receives positive acceleration while instantaneous
particle power is zero and fluid-relative dissipation is positive.

Three range audits retain source speed-square underflow, Reynolds/power
overflow before finite force formation, and overflowing direct relative
velocity between opposite large particle/fluid speeds. Native factored
forces remain finite. An optional Reynolds or extensive-power diagnostic
that genuinely cannot fit is recorded as null with its explicit reason;
the force-only audit does not claim those diagnostics are representable.
Nonfinite source forces remain in raw dumps. The range controls test
arithmetic behavior rather than empirical validity at extreme Reynolds
numbers.

Twelve resting/forward/reverse-fluid NVE/NVT/NPT/Langevin trajectories
reproduce positions, velocities, forces, spin, torque and pressure after
exact binary continuation, preserving the cached integration-force stage.
The dissipative model reports no conservative extended energy. Parameters
and selected IDs are embedded. Additional unit checks cover JSON forms,
staged/deleted-source continuation, full optional force moments and common
fluid/particle velocity boosts. Accelerated variants and RESPA were not run.
