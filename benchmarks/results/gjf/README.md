# GJF validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gjf --lmp build/reference-extra/lmp \
  --out /tmp/gjf-reproduction
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gjf --lmp build/reference-extra/lmp \
  --out /tmp/gjf-reproduction --restart-only
```

reference.json records source revision, executable hash and EXTRA-FIX package.
Source inputs, dumps, screen output, native inputs/checkpoints and actual
source binary restart files remain alongside results.json and
source-restart-controls.json. Parent LAMMPS source was not changed.

The 512 matched cold controls (4608 frames) cross all eight public methods,
both reported velocities, free/Morse/spring/velocity-drag forces, two cells,
full/partial groups and two timestep/c2 settings. Method seven uses its
explicitly derived timestep. Zero T removes generator path differences while
retaining GJ splitting, mass scaling, full/half phase and pressure. Maximum
absolute differences were 8.882e-16 position, 1.111e-16 velocity, 3.109e-16
force, 2.776e-17 potential, 3.513e-17 kinetic energy and 1.559e-19 pressure.

Thirty-two independent twelve-step controls cross every method, both velocity
choices and two settings. Decimal exponentials, rational formulas and square
roots compute the coupled kick/drift/shared-noise/spring recurrence at
100 digits without native coefficient or integration helpers. Largest errors
were 1.777e-15 position, 2.776e-16 reported/on-site velocity, 1.272e-15 force
and 3.331e-16 reported kinetic energy.

Sixteen harmonic controls each use 512 owners and sixteen steps. Independent
Gaussian initial positions and on-site velocities sample the analytic discrete
harmonic invariant. For h=dt*sqrt(c3/c1), spring k and mass m, its position
variance is T/k, full velocity variance is T/m*(1-h*h*k/(4*m)), and half
velocity variance is T/m. Position/full-velocity covariance is zero, while
position/half-velocity covariance is sqrt(c1)*h*T/(2*m). Source and native
means and covariance entries satisfy predefined six-standard-error bounds
from Gaussian second/fourth moments; the separately saved native on-site
velocity also matches its expected variance.

These controls use spring k=2, damping time one and dt=1 except method seven,
which uses c2=.2 and its derived dt. Methods three/seven use mass two; other
methods use mass one. All modes remain within the linear stability bound.
The expected full-velocity variance is 23.6 to 64.8 percent below T/m, making
the distinction from half velocity measurable. For example method seven
predicts .03524274015049413 instead of .1; source measures .03341756320073029
and native .03646604137153566. Parameter controls share fixed seeds and are
not independent replications. Source Marsaglia and native Python streams
differ. Earlier successful checks with smaller harmonic steps/spring strength
remain in the local build tree; final results use the stronger controls above.

Eighteen native controls (236 frames) cover springs with prescribed heat,
velocity drag, active driving, charges with recentering, and deleted-input
carry/reseed protocols that change methods and output convention. A separate
source/native protocol isolates the destination-step target clock using common
random numbers within each backend. Five steps at dt=.001 and seven at .002
recover T(n) through damping-subtracted noise-amplitude ratios to 1.666e-16
in source and 4.441e-16 natively. Eight exact checkpoints include interior
steps and both duplicate protocol boundary frames.

Two actual source tiny-step audits are separate from matched trajectories.
At r=1e-20, method two rounds c2 to one and c3 to zero, losing inertial drift.
Method four loses sqrt(1+4*r)-1, sets c2=0 and spuriously stops the velocity.
Native retains the small drift and unchanged stored cold velocity. Four
additional 500-digit checks retain dimensional noise for methods 1,2,4,8
at T=tau=1e200 and dt=1e-200, with maximum relative velocity error 2.221e-16.
An empty selection skips an unused invalid target expression.

All 561 native complete physical/on-site/random checkpoint continuations
are exact, including cached velocity-dependent forces, charges, protocol
clocks and Gaussian caches. Four additional actual source restart controls
(methods one/seven and both velocity choices) save three warm owners at
step five, continue seven steps, and reproduce every position, velocity and
force exactly from a source binary restart. The current source saves both
per-owner on-site velocities and per-rank Marsaglia state. Its manual's older
paragraph saying otherwise does not describe the consulted implementation.
These source tests keep the same rank count.

CLI checks compare automatic NumPy selection, explicit NumPy and an installed
wheel: CSV and extended XYZ bytes agree. A step-13 checkpoint with a nonempty
Gaussian cache continues to step 16 with exactly the uninterrupted physical,
hidden on-site and random state. See cli/verification.json and validation.json
for CLI and package-wide results.

All 2103 source tests passed in 474.447 seconds and all 2103 installed-wheel
tests passed in 424.149 seconds. The standard-library suite passed in
73.886 seconds with 647 NumPy-dependent skips. All 97 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
