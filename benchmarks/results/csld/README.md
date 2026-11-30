# CSLD normalized Gaussian velocity mixing

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.csld --lmp build/reference-extra/lmp \
  --out /tmp/csld-reproduction
```

reference.json records the source revision, executable hash and EXTRA-FIX
requirement. Raw source scripts, screen/thermo logs and physical dumps are
retained. No parent LAMMPS source was modified.

The 144 matched zero-target source controls contain 6192 configurations.
They cross laboratory/xz/y kinetic definitions, two damping times, two
timesteps, full/partial/moving-region groups, forcing and unequal masses.
The source CSLD cooling factor is exp(-dt/tau) on thermal velocity, giving
exp(-2*dt/tau) on its kinetic energy. Maximum absolute differences were
4.441e-16 in position, 6.107e-16 in velocity, zero in force, 1.111e-16 in
potential, 7.495e-16 in kinetic energy and 1.302e-18 in pressure. Summed
native per-action heat matches source cumulative heat within 7.217e-16.
The independently applied scalar action path matches these array trajectories
exactly. COM controls are isolated below, rather than included in matched
source cooling paths.

Forty-eight independent 16-step recurrences use 100-digit Decimal mass
roots, exponentials, COM projection, noise normalization, velocity mixing
and free drift. They cross three dt/tau ratios, two targets, COM and axis
biases and unequal masses. Maximum position, velocity and thermal-energy
errors were 3.553e-15, 8.882e-16 and 3.553e-15.

Four source/native positive-temperature conditional distributions use 2048
samples per implementation, crossing two temperatures and two coupling
ratios. Source resets the old velocity before each one-step sample while
retaining its Marsaglia stream. Native uses distinct seeds and a fixed
completed step. No random paths are compared pointwise. Eight more native
conditional controls use COM and component projections. All means and
variances satisfy predefined six-standard-error bounds, using the analytic
fourth central moment of a uniform mass-metric direction projection.
The corrected kinetic degree count and actual projected noise dimension
are retained separately in the raw statistics. Parameter controls share
specified seed sets and are not independent repeated seed ensembles.

The tested law is normalized finite-step CSLD mixing. With carry c and
normalized random energy Q, E[K_new|K]=c^2*K+Q and
Var[K_new|K]=4*c^2*K*Q/d. Its fourth central moment is
3*Var^2*d/(d+2). This is not a test of an unnormalized OU update or exact
CSVR gamma-energy stationarity at arbitrary timestep.

Thirty native continuation controls (403 frames) cover point, sphere and
body geometry across eight ensemble settings, plain Langevin without a
velocity-dependent mechanical model, active MDR memory, dynamic charges and
a deleted-input ramped protocol. Two additional range controls use
500-digit dimensional calculations: zero-field heating with dt/tau=1e-400
retains energy 2.9999999999999994e-200, and a carry whose square underflows
retains energy 3.667874584177687e-48. Relative differences are at most
2.221e-16. The latter check computes old energy directly in Decimal to avoid
an overflowing ordinary floating-point velocity square in the test oracle.

Three actual source bias audits identify intentional native differences.
The source temp/com path changes center velocity by 0.022095788281250944 at
zero target and 0.03681128162205659 at target 0.2, while native changes are
below 5.552e-17. Source computes COM bias from fresh random velocities before
removing it from held old velocities. The source xz partial path changes an
inactive y velocity by 0.23003676378587493, while native retains it exactly;
source mixes unprojected noise before restoring the inactive old bias.
Inputs, raw source trajectories and native checkpoint controls are retained.
Native projects both fields into the same thermal subspace and restores the
old bias. These cases are not presented as matched source trajectories.

All 179 source-case/native/audit/range physical checkpoint tails are exact,
including cached velocity-dependent forces, finite geometry, history,
pressure, charges and independently embedded bath state. Native random
streams use absolute completed steps and parameters; no hidden sequential
random phase or original input is required. Native reports per-action heat
without a cumulative ledger or conserved extended energy.

The earlier benchmark failure from an overflowing initial-energy test oracle
is retained in csld-before-overflowing-oracle. The complete intermediate run
using a production kinetic observer for the range reference is retained in
csld-before-independent-range-energy. Final results above were regenerated
with a fully independent 500-digit range-energy calculation.

All 2050 source tests passed in 382.421 seconds and all 2050 installed-wheel
tests passed in 380.901 seconds. The standard-library run passed in 67.273
seconds with 605 NumPy-dependent skips. All 32 focused tests, 11 historical
checkpoint checks, examples, scoped style and repository whitespace checks
passed. Scalar/NumPy CLI physical fields and output are exactly equal,
installed output is byte-identical and automatic restart from step 13
through 16 is exact. See validation.json and cli/verification.json.
