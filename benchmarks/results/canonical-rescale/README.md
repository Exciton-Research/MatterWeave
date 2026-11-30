# Canonical stochastic velocity rescaling

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.canonical_rescale --lmp build/reference-extra/lmp \
  --out /tmp/canonical-rescale-reproduction
```

reference.json records the source revision, executable hash and required
EXTRA-FIX package. Raw source inputs, dumps and screen logs are retained.
No parent LAMMPS source was modified.

The 192 matched deterministic source controls use zero bath temperature,
where the CSVR energy transition reduces to exponential cooling independent
of the random draw. Their 8256 configurations cover laboratory/COM/xz/y
kinetic definitions, two damping times, two timesteps, complete/partial/
moving-region selections, uniform forcing and equal/unequal masses.
The maximum absolute errors were 8.882e-16 in position, 4.997e-16 in velocity,
zero in force, 1.111e-16 in potential, 4.997e-16 in kinetic energy and
7.590e-19 in pressure. Per-action native heat sums match the source cumulative
heat within 6.107e-16. The independent scalar action path matches the array
trajectory exactly in these controls.

Twenty-four independent 16-step controls calculate the energy transition,
thermal velocities and free center drift with 100-digit Decimal arithmetic,
including an independently evaluated exponential. They cover three dt/tau
ratios, two targets, COM bias and unequal masses. Maximum position, velocity
and thermal-energy errors were 2.665e-15, 8.882e-16 and 4.441e-15.

Two source/native conditional distribution controls use 2048 samples each.
The source resets initial velocities before each one-step run, retaining its
sequential Marsaglia stream. Native samples use distinct seeds and the same
initial completed step. The two generators are not matched pointwise.
The expected conditional mean/variance follow the noncentral chi-square
transition. The analytic fourth central moment sets the sampling error
of the measured variance about the known mean. Each mean and variance
passes its predefined six-standard-error bound. Individual native energies
and all observed/expected moments are retained.

Nine additional native stationarity controls start from gamma-distributed
canonical kinetic energies. They cross three temperatures and three coupling
ratios, with 2048 samples per control, and check the output gamma law's mean
and variance using its analytic fourth moment and the same predefined bounds.
These parameter controls share their specified numerical seed sets and are
not independent repeated seed ensembles. No statistical bounds were fitted
to observed outcomes.

Thirty native continuation controls (403 frames) cover point, sphere and
body geometry with the existing eight ensemble settings, plain Langevin
without a velocity-dependent mechanical model, active MDR contact memory,
dynamic charges and a deleted-input ramped protocol. All 224 complete
physical checkpoint tails, including the 192 source cases and two range
audits, are exact. Native random draws are keyed by absolute step and seed;
no hidden sequential generator phase or original input is required.

Two actual source audits expose cancellation when exp(-dt/tau) rounds to
one before its complement is formed. For initial energy 3e-200, source
retains 3e-200 in both audits; native gives 0.7279222782739739 and
6.022303586725318e-200. Those transitions agree with 500-digit dimensional
calculations within relative error 2.221e-16. These intentional range
extensions are reported separately from matched source paths. The earlier
successful benchmark before range-error message cleanup is retained in
canonical-rescale-before-range-diagnostics; final evidence above was
regenerated through the finished implementation.

Source CSVR keeps cumulative heat and sequential random state. Native exposes
per-action heat, retains ordinary checkpointed physical state and parameters,
and generates draws from absolute completed steps. It does not expose a
cumulative heat ledger or conserved extended energy. Fractional kinetic
corrections use a continuous chi-square variate natively; source truncates
its noise-sum degrees to an integer. These are explicit numerical/output
conventions, not claims of arbitrary source-script compatibility.

All 2029 source tests passed in 381.319 seconds and all 2029 installed-wheel
tests passed in 378.133 seconds. The standard-library run passed in 69.108
seconds with 601 NumPy-dependent skips. All 31 focused tests, 11 historical
checkpoint checks, examples, scoped style checks and repository whitespace
checks passed. Scalar and NumPy CLI output/physical frames are exactly equal
for the example; installed output is byte-identical and automatic restart
from step 13 through 16 is exact. See validation.json and cli/verification.json.
The initial automatic CLI test omitted the required dump filename; its setup
error and prior outputs remain in cli-before-automatic-dump-setup.
