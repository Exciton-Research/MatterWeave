# BAOAB validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.baoab --lmp build/reference-extra/lmp \
  --out /tmp/baoab-reproduction
```

reference.json records revision, executable hash and EXTRA-FIX requirement.
All source inputs, screen output, full-precision dumps, native inputs and
checkpoint records remain alongside results.json. No parent source was changed.

The 128 matched cold controls (1152 configurations) cross ordinary/projected
noise, free/Morse/spring/velocity-drag forces, two cells, full/partial owner
selections, two damping times and two timesteps. Zero T removes generator
path differences while retaining BAOAB kicks, both half drifts, damping,
mass scaling and heat. Maximum absolute differences were 8.882e-16 position,
2.429e-17 velocity, 3.109e-16 force, 2.776e-17 potential energy, 7.807e-18
kinetic energy, 6.560e-18 heat and 1.559e-19 pressure.

Twenty-four independent controls comprise sixteen twelve-step, 100-digit
BAOAB/spring/noise-projection/heat recurrences and eight closed free-cooling
solutions. The recurrences use Decimal exponentials, square roots, direct
mass-weighted momentum projection, physical kicks and drifts without native
integration helpers. Largest position, velocity, force and heat errors were
2.665e-15, 1.666e-16, 2.069e-15 and 1.666e-16; closed position/velocity
solutions differed by at most 2.665e-15.

Eight stochastic source/native controls each use 2048 initially resting owners
with four masses, crossing two temperatures, two damping times and ordinary/
projected noise for one full BAOAB step. For q=T*(1-exp(-2*dt/tau)), unprojected
velocity covariance is q*delta_ij/m_i and projected covariance is
q*(delta_ij/m_i-1/M). Analytic Gaussian fourth moments set predefined
six-standard-error bounds on each mass group's Cartesian means and second
moments, including cross-owner correlations from projection. Total kinetic
energy follows q/2 times chi-square with 3*N or 3*(N-1) degrees. Both backends
pass these checks. Projected net random momentum vanishes to rounding.
Source Marsaglia and native Python streams differ, and shared fixed seeds
across controls are not independent statistical replications.

Ten native controls (132 frames) exercise springs with prescribed heat,
velocity-dependent drag, active driving, dynamic charges with recentering,
and deleted-input carry/reseed protocols with changed momentum projection.
A separate source/native two-stage ramp crosses five steps at dt=.001 and
seven at dt=.002. Constant/ramped paths share random numbers within each
backend. Damping-subtracted noise-amplitude ratios recover the current
destination-step temperature T(n), with maximum errors 1.666e-16 in source
and 2.776e-16 natively. Eight exact checkpoints cover interiors and both
duplicate boundary frames after removing original native inputs.

Two actual source audits are separate from matched trajectories. With one
resting owner and zero yes, source motion and kinetic energy stay zero,
but source heat becomes -0.09747403539849629: its tally precedes the
momentum correction. Native includes the correction and retains zero heat.
For T=tau=1e200 and dt=1e-200, the source's gamma*dt product underflows before
expm1, losing all noise. Native retains kinetic energy
1.0490506742095808e-199. A separate 500-digit recurrence matches the native
small dimensional noise to relative velocity error 2.221e-16. An empty-group
control skips an unused invalid target expression and preserves coordinates.

All 158 complete physical/random/heat checkpoint continuations are exact,
including velocity-dependent force caches, independent charge state and
protocol clocks. CLI checks compare automatic NumPy selection, explicit
NumPy and an installed wheel, then compare full state after saving at step
13 and continuing to step 16. The odd draw count at step 13 retains a
nonempty Gaussian cache. See cli/verification.json and validation.json for
CLI and package-wide results.

All 2090 source tests passed in 409.748 seconds and all 2090 installed-wheel
tests passed in 435.256 seconds. The standard-library suite passed in
65.348 seconds with 637 NumPy-dependent skips. All 84 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed. CLI state/force/pressure/noise/heat continuation
is exact at step 16; final heat is -0.016627249379167878.
