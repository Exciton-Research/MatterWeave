# Per-particle force-replacement validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.force_override \
  --lmp /path/to/lmp --out benchmarks/results/force-override
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/force-override.md).

[results.json](results.json) retains 1400 matched controls, 5040 source
frames, three separate audits, forty independent checks and sixteen exact
native continuations. Largest source error divided by max(1,abs(native))
is 1.986e-15. The matrix covers point/sphere/body/mixed owners,
orthogonal/skew/unwrapped geometry, whole/subset/empty groups, preserved/
zero/mixed/equal-expression/particle-expression components, moving regions,
shifted LJ and constant-force composition, and later additive forces.
Three hundred twenty NVE trajectories contain nine frames each. Matched
quantities include energy, original selected force, retained base virial,
force-stage arrays, center positions and velocities. Full-precision data,
inputs, dumps/screens and endpoint power diagnostics remain per control.
Endpoint response diagnostics are labeled separately from cached forces
when a field depends on velocity.

Thirty-six independent 100-digit motion and power checks cover constant
and step-ramped forces with preserved/replaced component masks. The exact
discrete ramp position includes the velocity-Verlet cubic term
B_step*dt^2*(n^3-n)/(6*m), and velocity uses the trapezoidal ramp integral.
Closed partial-force acceleration gives position (2.5,0,1.45) and velocity
(2,-1,.7) at time one in the mass-2 example. Zero force preserves initial
velocity exactly and leaves an initially resting owner fixed. A force
-.1*x approaches the closed mass-2 cosine trajectory at second order in dt.

Separate audits retain source evaluation of a singular field outside its
region, original-force sum overflow with an exactly cancelling final sum,
and source/native permission for static final zero-force minimization.
Native selection short-circuits excluded owners and extensive sums retain
exact cancellation. The earlier minimization rejection record is retained
as before-projected-minimization.native.json; current static minimization
checks have a [separate archive](../projected-minimization/README.md).
Source nonfinite totals remain in screens and are strings in JSON. The
early-thermo-reset files retain the initial failed output configuration;
finished controls apply precision/normalization after selecting thermo
columns.

Sixteen point/sphere/body/mixed NVE/NVT/NPT/Langevin trajectories reproduce
positions, velocities, forces, spin/angular momenta, quaternions, torques
and pressure exactly after native continuation. Ordered models, fields,
regions and cached force-stage data are embedded. Source comparisons
measure center motion; orientation equality with source rotation methods
is not claimed. Unit checks additionally cover direct pair/bond kernel
ordering, later callbacks, velocity-field equivalence to viscous drag,
JSON forms, deleted-source staged continuation and pressure-enabled
restart after a pressure-free save. Accelerated variants, RESPA and
magnetic precession replacement were not executed.
