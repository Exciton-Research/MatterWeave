# Gaussian isokinetic validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.isokinetic --lmp build/reference-extra/lmp \
  --out /tmp/isokinetic-reproduction
```

reference.json records source revision, executable hash and EXTRA-FIX package.
All source inputs, screen output, full-precision dumps, native inputs and
checkpoint records remain alongside results.json. No parent source was changed.

The 96 matched source controls (864 configurations) cross constant fields,
Morse, displaced particle springs and velocity drag, two cells, four timesteps
and three mass scales. The source comparisons avoid the zero-force singularity
that is audited separately. Maximum absolute errors were 8.882e-16 position,
8.327e-17 velocity, 3.123e-16 force, 5.552e-17 potential, 6.939e-17 kinetic
energy and 1.559e-19 pressure. Native kinetic drift from its exact captured
target was at most 6.939e-18 over these controls.

Twenty-four independent twelve-step, 100-digit coupled Minary recurrences
cross two force families and twelve mass/timestep settings. They use direct
Decimal hyperbolic functions, force refresh and coordinate drift without
native integration helpers. Largest position, velocity, force and kinetic
errors were 8.882e-16, 2.221e-16, 6.280e-16 and 8.882e-16. Eight additional
closed one-particle turns use sech/tanh velocities and the discrete midpoint
position sum; largest position/velocity error was 8.882e-16.

Four 500-digit range controls cover large velocity with small mass, tiny
force, a strong turn and an almost opposite force. Maximum scaled velocity
error was 2.576e-14. The latter two also exercise the exponential rather than
small-interval series flow. The near-opposite case preserves a transverse
initial velocity 1e-150 and produces a finite final transverse velocity
5.8187178808999746e-6. Native uses exact component products, a rational captured
energy, stable parallel/transverse flow and rounding projection onto its shell.

Three actual source audits are separate from matched trajectories: zero
force divides by zero, a collinear force overflows hyperbolic coefficients,
and an almost opposite force loses its small denominator. All three source
runs exit zero in this archive but emit nonfinite motion. Native free and
exactly collinear velocities remain unchanged; the near-opposite result agrees
with the independent 500-digit calculation. The native non-collinear bound
h*sqrt(b)<=700 is explicit, and zero initial kinetic energy is rejected.

Ten native controls (136 frames) cover zero-force spring starts, drag, active
driving, dynamic charges and recentering, plus deleted-input protocols that
retain the captured shell or leave/re-enter after force-driven NVE motion.
A retained segment carries its exact target; a new segment captures its changed
kinetic energy. A separate source/native two-stage field trajectory crosses
five steps at dt=.001 and seven at dt=.002. Maximum position and force errors
are zero, and velocity error is 3.817e-17. Four exact checkpoints include
interior and duplicate boundary frames after removing the input file.

All 117 complete physical/kinetic-shell checkpoint continuations are exact,
including cached velocity-dependent force phase, independent charge state,
owner count and protocol progress. The initial frame contains the captured
positive kinetic target. A scheduled operation that deliberately changes
kinetic energy is rejected on the next force flow.

CLI checks compare automatic NumPy selection, explicit NumPy and an installed
wheel: CSV and extended XYZ bytes agree exactly. Saving at step 13 and
continuing to step 16 reproduces the uninterrupted physical state, force,
pressure and captured-shell phase exactly. The captured target is
0.11605000000000001. See cli/verification.json and validation.json for CLI
and package-wide results.

All 2116 source tests passed in 428.899 seconds and all 2116 installed-wheel
tests passed in 398.722 seconds. The standard-library suite passed in
71.474 seconds with 658 NumPy-dependent skips. All 110 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
