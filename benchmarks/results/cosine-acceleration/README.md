# Cosine acceleration validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.cosine_acceleration \
  --lmp /path/to/lmp --out benchmarks/results/cosine-acceleration
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. The local reference includes MISC. See
[definitions and references](../../../docs/cosine-acceleration.md).

[results.json](results.json) retains 280 matched controls and 1008 source
frames, two separate audits, forty independent checks and twelve exact
native driven ensemble continuations. Largest source error divided by
max(1,abs(native)) is 1.291e-15 across forces, potential energies, default
virials, positions and velocities. Inputs, particle data, full-precision
dumps/screens and complete native force/trajectory records remain available.

The matrix covers point/sphere/body/mixed particles, orthogonal/skew and
unwrapped cells, whole/subset/empty groups, signed/zero drive and both
isolated drive and shifted LJ composition. Static controls perturb world
positions and recompute forces. Sixty-four driven trajectories contain
nine frames each. The source drive contributes no potential energy or
virial, matching native defaults. Native optional position moments are
checked independently and in checkpoint ensembles; they are external
force moments, not scalar-energy derivatives. Source center-trajectory
comparisons do not claim finite-body rotational integrator identity.

Thirty-six random 100-digit trigonometric force formulas agree within
floating point precision. Closed masses one/three at opposite cosine
extrema receive forces +.5/-1.5 from common acceleration amplitude .5.
A hundred constant-phase velocity-Verlet steps match analytic positions
and velocities within 3.997e-15, with a bound derived from repeated
velocity rounding. For a particle moving through the cosine phase, closed
position/velocity errors at dt .01/.005/.0025 are 7.818e-7, 1.955e-7 and
4.887e-8, showing second-order convergence. A closed rectangle carries
exactly two units of mechanical work while the reported potential energy
remains zero, explicitly verifying the nonconservative interpretation.

Two separate audits use a (.1,.1,1e308) cell. Source raw 2*pi*z overflows
before dividing by cell length, producing NaN forces for a finite periodic
phase. Source zero amplitude also multiplies that invalid cosine by zero.
Native reduces the angle first and skips phase evaluation for zero drive,
retaining finite forces in both cases. Nonfinite source JSON values are
strings. Processor face areas remain finite in these slender cells.

Twelve point/sphere/body NVE/NVT/NPT/Langevin runs reproduce positions,
velocities, forces, shape orientations/spin, torques, pressure and reported
extended energy exactly after binary continuation. The driving model,
selection and position-moment setting are embedded. Reported extended
energy is not asserted to be conserved under external drive. Separate
unit checks cover staged protocols, deleted source JSON and minimization
rejection through both direct and run-file APIs.
