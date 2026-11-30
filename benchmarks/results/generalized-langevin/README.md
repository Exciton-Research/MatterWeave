# Generalized Langevin validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.generalized_langevin --lmp build/reference-extra/lmp \
  --out /tmp/gle-reproduction
```

reference.json records source revision, executable hash and EXTRA-FIX package.
Source inputs, drift/covariance files, screen output and full-precision dumps
remain alongside native inputs, checkpoints and results.json. The parent
LAMMPS source was not changed. Source heat is read through ecouple because
the consulted implementation does not enable its advertised f_ID scalar.
The earlier failed scalar-output smoke probe remains in the local build tree.

There are 320 matched zero-temperature controls and 2880 configurations:
five drift families (scalar, diagonal, rotational, symmetric coupled and
three-dimensional), four force families (free, Morse, spring, velocity drag),
two cells, full/partial selections, two strides and two timesteps. Zero T
removes differing random paths while retaining matrix evolution, physical
kicks, cadence, mass scaling and heat. Maximum absolute differences were
1.333e-15 position, 8.792e-15 velocity, 3.109e-16 force, 5.552e-17 potential,
3.662e-15 kinetic energy, 3.659e-15 heat and 4.825e-18 pressure.

Twenty independent controls comprise sixteen twelve-step, 100-digit
coupled OU/Verlet/spring/auxiliary/heat recurrences and four independent
100-digit symmetric covariance roots for auxiliary initialization. Decimal
exponentials and trigonometric series supply the propagator and analytic
noise for damped rotations; no native matrix propagator is used in the
oracle. Largest error across all these checks was 2.727e-15.

Eight statistical controls each use 512 owners, sixteen MD steps and
1536 Cartesian samples. They cross coupled rotation, three-dimensional
rotation and fixed nonequilibrium covariance, strides one/three and two
masses where specified. Analytic matrix evolution gives the finite-time
covariance from p=0 and an independently sampled C_ss auxiliary marginal:
C(t)=C-E(t)*(C-C_initial)*E(t). Source physical momenta and native full
augmented momenta pass predefined six-standard-error checks for every mean
and second moment. Covariance errors use the Gaussian fourth-moment formula.
These fixed-seed parameter controls are not independent replications.
Source and native random generators and square-root conventions differ.

Ten additional native controls (132 frames) cover springs with scheduled
heat, drag, active driving, dynamic charges and recentering, plus deleted-input
protocols with carried or reset seeds, changed drift matrices and changed
stride. A separate two-stage source/native control crosses five steps at
dt=.001 and seven at dt=.002 with stride three. Within each backend,
constant/ramped paths share random numbers. Damping-subtracted noise ratios
recover T(n-1) to 5.219e-15 in source and 2.499e-16 natively. Eight checkpoints
include interior stages and both duplicate stage-boundary frames.

Two actual source audits are separate from matched trajectories. At dt=1e-20,
source covariance subtraction loses all physical noise; native retains
kinetic energy 1.666108629785987e-19. A fixed covariance diag(.01,1) exposes
source auxiliary initialization copying the physical and auxiliary columns
into alternating Cartesian rows. For 2048 owners, the resulting predicted
physical variances are .0020897873368230873 and .005467814986598453. Measured
source variances .0021238499168326755 and .005553118905163138 satisfy their
six-standard-error bounds. Native correctly uses the second variance for
all rows, measuring .005587075770924379. The default equal canonical
component variances are unaffected by this source initialization mismatch.

Two native range controls cover a 500-digit diagonal small-step noise
recurrence (maximum relative velocity error 2.443e-15) and an empty group
with an unused invalid temperature expression. All 350 checkpoint checks
retain complete physical state, auxiliary momenta, random state and cached
Gaussian, cumulative heat, force caches and embedded protocol exactly.

CLI checks compare automatic NumPy selection, explicit NumPy and an installed
wheel. CSV and extended XYZ bytes agree exactly. A checkpoint at step 13
retains a nonempty cached Gaussian and continues to step 16 with the same
complete physical/auxiliary/random/heat state as uninterrupted execution.
The final heat is -0.0009408828752038982. See cli/verification.json and
validation.json for package-wide validation results.

All 2077 source tests passed in 428.020 seconds and all 2077 installed-wheel
tests passed in 389.172 seconds. The standard-library suite passed in
95.503 seconds with 627 NumPy-dependent skips. All 76 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
