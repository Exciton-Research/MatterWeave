# Prony-memory Langevin validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.prony_langevin --lmp /path/to/lmp \
  --out /tmp/prony-reproduction
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.prony_langevin --lmp /path/to/lmp \
  --out /tmp/prony-reproduction --restart-only
```

reference.json records source revision, executable hash, EXTRA-FIX package
and actual GLD_UNIFORM_DISTRO default. Inputs, full-precision dumps, screen
output, native inputs/checkpoints and actual source binary restart files
remain beside results.json and source-restart-controls.json. Parent source
was not changed.

The 384 cold matched source controls (3456 frames) cross one/two/three-term
kernels including a zero coefficient, free/Morse/spring/velocity-drag forces,
two cells, full/partial groups, two timesteps, frozen/sampled initialization
and combined noise projection on/off. Zero T removes generator path differences
while preserving memory feedback and integration order. Maximum absolute
errors were 8.882e-16 position, 3.470e-17 velocity, 3.110e-16 force,
5.552e-17 potential, 4.337e-18 kinetic energy and 1.559e-19 pressure.

Forty-eight separate 100-digit twelve-step recurrences span uniform/Gaussian
noise, projected/unprojected increments, three kernels and four settings.
They use explicit auxiliary initial conditions and direct Decimal exponential,
noise, physical/memory kicks, coordinate drift and spring refresh formulas
without native integration helpers. Largest position, velocity, auxiliary
and force errors were 1.333e-15, 2.776e-16, 1.111e-16 and 8.535e-16.
Eight closed zero-kernel Newtonian limits agree within 1.333e-15.

Twenty-four stochastic source/native controls each use 1024 owners for one
step. They cross one/two-term kernels and a zero-weight term, two masses,
frozen/sampled initialization and combined noise projection on/off. Source
and native use independent uniform generators. The analytic covariance
includes initial Var(S_k)=T*c_k/tau_k and noise
q_k=2*T*c_k/dt*(1-exp(-dt/tau_k))^2. For zero projection, the same noise mean
is subtracted from every owner/term, producing both term and owner correlations.
The recorded analytic covariance and cross-owner covariance account for these
correlations in each mean and second-moment error bound. Gaussian fourth-moment
bounds are conservative for these linear combinations of independent uniform
inputs, whose excess kurtosis is negative. All controls satisfy predefined
six-standard-error bounds. Source initial auxiliary-force sums are independently
inferred from first-step coordinate drift and match their expected variances.
Fixed seeds across parameter controls are not independent replications.

Eighteen native controls (236 frames) cover both distributions, one/two-term
memory, springs, velocity drag, active driving, charges with recentering and
deleted-input carry/reseed protocols that change coefficients and distribution.
A separate source/native protocol crosses five steps at dt=.01 and seven at
.02. Within each backend constant/ramped paths share their stream. Recursive
reconstruction of auxiliary innovations from velocities isolates T(n-1), with
maximum inferred temperature errors 2.221e-15 in source and 1.943e-15 natively.
Eight exact checkpoints cover interior steps and both duplicate boundary frames.

Four native range controls include 500-digit small-step dimensional noise in
both distributions, equal-decay auxiliary forces of opposite sign near 1e308,
and an empty group with an unused invalid target. Small-noise velocity/auxiliary
errors are at most 8.882e-16 relative. Two actual source audits are separate:
the source takes an infinite noise prefactor before multiplying a rounded zero
complement, or generates infinite noise before completely projecting it out
for one owner/term. Both archived source runs exit zero but emit nonfinite
motion. Native retains finite small auxiliary forces/velocities in the first
case and exactly zero canceled noise in the second.

All 440 native complete physical/auxiliary/random checkpoint continuations
are exact, including cached velocity-dependent force phase, charge state and
embedded protocol. Four additional actual source binary restart controls use
three warm owners with a partial group, one/two terms and both initialization
and projection choices. Each reproduces all positions, velocities and forces
for seven further steps exactly. The consulted source saves auxiliary forces
and per-rank Marsaglia state despite its older manual paragraph. These tests
keep the same rank count.

CLI checks compare automatic NumPy selection, explicit NumPy and an installed
wheel: CSV and extended XYZ bytes agree exactly. Step 13 continues to step 16
with the uninterrupted complete physical/auxiliary/random state. A separate
Gaussian variant saves at step 12 with a nonempty cached Gaussian, deletes
its original input, and continues exactly to step 16 in source and installed
executions. See cli/verification.json, cli/gaussian-verification.json and
validation.json for CLI and package-wide results.

All 2144 source tests passed in 405.826 seconds and all 2144 installed-wheel
tests passed in 407.832 seconds. The standard-library suite passed in
67.649 seconds with 681 NumPy-dependent skips. All 138 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
