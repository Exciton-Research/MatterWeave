# Fast-forward Langevin: complete source and independent validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.fast_forward_langevin --lmp build/reference-extra/lmp \
  --out /tmp/ffl-reproduction
```

reference.json records revision, executable hash and EXTRA-FIX requirement.
All source inputs, screen/thermo output, full-precision position/velocity/
force dumps and native input/checkpoint records remain beside results.json.
No parent LAMMPS source was changed.

The 256 matched source controls contain 2304 configurations, crossing all
four flip modes, free/Morse/spring/velocity-drag forces, two cells, full/
partial integration groups, two damping times and two timesteps. Zero target
removes the pointwise RNG difference while retaining source split order,
flip branches, mass scaling, physical kicks and heat. Maximum absolute
errors were 8.882e-16 in position, 3.123e-17 in velocity, 3.109e-16 in force,
2.776e-17 in potential energy, 8.674e-18 in kinetic energy, 7.969e-18 in
cumulative thermostat heat and 1.491e-19 in pressure. Unselected owners
retain stored positions and velocities in both implementations.

Forty independent controls comprise 32 twelve-step, 100-digit OU/kick/
position/flip/heat recurrences and eight closed free cooling solutions.
The independent calculations use Decimal exponentials, square roots and
reflection/rescaling formulas without native integration helpers. Largest
position, velocity, force and heat errors were 8.882e-16, 1.943e-16,
7.685e-16 and 4.441e-16. Closed position/velocity/energy checks differed by
at most 8.882e-16.

Eight stochastic source/native controls each use 2048 owners for one full
two-half-bath step, crossing all flip modes and two masses. Their free
radial kinetic energy has the noncentral chi-square law inherited from OU
motion: flips preserve candidate speed and isotropic Gaussian radial
transitions. The analytic mean, variance and fourth central moment set
predeclared six-standard-error bounds. The no-flip case also checks all
Gaussian component means/variances; hard retains component signs and
rescale retains the old direction within 3.331e-16.

For continuous no-flip/hard/soft directional distributions, source/native
empirical cosine CDFs pass a predefined DKW bound of 0.12184216272002532.
It follows from two one-sample bounds and a union bound at failure
probability 1e-6 per control. Largest observed distance was 0.02978515625.
The degenerate rescale direction is checked geometrically rather than by
a CDF sensitive to rounding at its point mass. Source Marsaglia and native
Python noise are intentionally different. Fixed seeds across parameter
controls are shared numerical controls, not independent seed ensembles.

A separate source/native protocol control isolates the lagged target clock
with shared random numbers within each implementation. Constant-temperature
and ramped free no-flip trajectories use the same generator sequence;
subtracting deterministic damping and taking the noise-amplitude ratio
recovers the temperature used at every step. It crosses five fine and seven
coarse steps, including the source's first/last split conventions. Maximum
inferred temperature error was 2.776e-16 in source and 2.221e-16 natively.
Eight checkpoints span interior steps and both duplicate boundary frames,
with the original native input removed. This clock check does not fit or
compare independent source/native random paths pointwise.

Eighteen additional native controls (236 frames) cover springs with scheduled
heat, velocity drag, active drives, dynamic charges with recentering, and
deleted-input carried/reseeded protocols. Three actual source audits isolate
zero-direction rescale (cold/warm) and small-time noise loss. Source exits
successfully in these archived runs but emits nonfinite states for the two
zero-direction cases. Native selects the sampled direction when none exists,
retaining finite kinetic energies zero and 0.03600703190167562. In the
small-time case source retains zero motion, while native retains kinetic
energy 5.648221286415006e-200 from the dimensional noise product. These are
separate conventions/range audits, not matched source trajectories.

Three native range controls cover large representable velocity rescaling,
small dimensional noise and an empty integration group with an unused bad
target expression. The first two match 500-digit full half-step calculations
within scaled velocity error 4.441e-16. All 296 complete physical/random/heat
checkpoint continuations are exact, including velocity-dependent force
caches, independent charge state and protocol clocks.

The phase registry is shared with the existing Brownian algorithms without
changing their names, serialized parameters or update equations. The focused
suite includes all prior Brownian variants and generic custom integrators;
all 11 archived historical checkpoint cases also retain exact continuation.
The original example's additional scheduled heat drive remains in
cli-before-conservative-example and build/ffl-before-conservative-example.json.
The final example uses conservative springs so its FFL heat tally can be
interpreted separately from other prescribed heating.

All 2062 source tests passed in 400.038 seconds and all 2062 installed-wheel
tests passed in 401.826 seconds. The standard-library run passed in 68.118
seconds with 614 NumPy-dependent skips. All 61 focused tests, 11 historical
checkpoint checks, examples, scoped style and repository whitespace checks
passed. Automatic/explicit NumPy/installed CLI output is byte-identical.
Full CLI checkpoint state, force, pressure and random/heat phase agree exactly
at step 16 after saving at step 13; heat is -0.03044539245848188. See
validation.json and cli/verification.json plus cli/heat-verification.json.
