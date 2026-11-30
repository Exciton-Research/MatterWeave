# Spherical Brownian directors: completed validation

Run from matterweave with NumPy and the unchanged-source executable:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.brownian_sphere --lmp build/reference-active/lmp \
  --out /tmp/brownian-sphere-reproduction
```

Source revision and binary hash are in reference.json. Raw source inputs,
screen/thermo logs and dipole/center dumps are retained beside native inputs,
physical trajectories and restart archives. No parent LAMMPS files changed.

All 128 deterministic source controls passed, with 1152 configurations.
They cross geometric/projection schemes, planar/full motion, two cells,
whole/partial groups, two rotational frictions, two timesteps and field/
active force families. Native world directors are compared to source dipoles;
source sphere motion has no quaternion or full-body twist to compare.
Maximum absolute errors were 4.441e-16 in coordinates, 1.388e-17 in velocity,
1.388e-17 in force, 3.469e-17 in torque, 9.992e-16 in directors, 1.110e-16
in potential energy and 2.711e-20 in pressure components/scalars.

Seventy-two independent controls comprise 48 eight-step, 100-digit director,
center and random-noise recurrences across both schemes and all distributions,
plus 24 closed constant-axis rotations. The independent geometric calculation
uses Decimal sine/cosine series, rather than the native quaternion/trigonometric
implementation. Maximum director error was 2.082e-17, position error 1.777e-15
and scaled drift-velocity error 2.223e-16.

Eight statistical controls each evolve 512 spheres for 64 steps, crossing
both schemes, both stochastic distributions and full/planar motion. Each
implementation uses a fixed seed across controls, not eight independent
seed ensembles. Source Marsaglia and native Python generators/draw order
differ. Translation tests use D=T/gamma_t and predeclared six-standard-error
mean, mean-square and cross-covariance bounds. Uniform finite-step fourth
moments enter their standard errors. Orientation uses exp(-2*Dr*t) on S2
and exp(-Dr*t) in the plane, with the corresponding continuum second moment.

The predefined orientation allowance is six standard errors plus
16*Dr^2*t*dt. For Gaussian tangent increments S=|delta_perp|^2 has
E[S^2]=32*(Dr*dt)^2; the projection remainder bound from
(1+S)^(-1/2) is at most 3*E[S^2]/8=12*(Dr*dt)^2 per step.
The geometric cosine remainder is at most E[S^2]/24; adding the continuum
exponential remainder leaves both under the stated conservative coefficient.
Uniform projected isotropic covariance has no larger fourth-moment bound.
Planar bounds are smaller and retain the same allowance. This is a stated
finite-step bias allowance, not a fitted tolerance or a pointwise random
trajectory match. The largest observed orientation discrepancy was 2.133
continuum standard errors. Raw moments and all bounds are in results.json.

Twenty native controls (262 frames) cover both schemes, all three noise
modes, fields, active forces, dynamic charges with recentering, and deleted-
input carried/reseeded protocols. Three range controls cover large geometric
angles, projection increments beyond floating-point range and an empty group
with otherwise overflowing unused noise amplitude. All 159 physical/random
checkpoint continuations are exact, including auxiliary momenta, quaternion,
force/torque caches, energy, pressure, charges and cached Gaussian state.

The first source setup omitted the fixture's nonzero charges, and its raw
failure remains in brownian-sphere-before-source-charge-setup. A subsequent
source comparison exposed the legacy planar projection convention: transverse
noise is suppressed, but transverse deterministic torque is retained. The
implementation and focused regression now match that convention; earlier raw
results remain in brownian-sphere-before-planar-projection-torque. Final
results above were regenerated through the finished implementation. Existing
point/body Brownian algorithms retain their previous numerical conventions.

All 2019 source tests passed in 391.798 seconds and all 2019 installed-wheel
tests passed in 390.105 seconds. The standard-library run passed in 69.992
seconds with 599 NumPy-dependent skips. All 47 focused tests, 11 historical
checkpoint checks, examples, CLI byte comparisons, style and whitespace
checks passed. An additional frozen-center CLI control saves a nonempty
Gaussian cache at step 13 and continues exactly through step 16 in source
and installed builds. See validation.json and cli/ verification records.
