# Contact and force fabric validation archive

Reproduce with NumPy and serial LAMMPS containing GRANULAR and EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.fabric \
  --lmp /path/to/lmp --out benchmarks/results/fabric
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/fabric.md).

[results.json](results.json) retains 127 matched controls, 254 static source
frames, two separate source audits, eleven independent analytic checks and
twelve exact native continuations. Each static input runs one step without
integration. Raw input decks, sphere data, screen output, source tensors,
native physical contact metadata and sampled forces remain available.
Matched counts are exact; the largest tensor error divided by
max(1,abs(native)) is 1.316e-13. The largest independent absolute error is
8.89e-16.

Controls exercise contact, branch and normal-force fabric for N-M and LJ
pairs, plus tangential-force fabric for damped frictional Hooke contacts
with uncapped and Coulomb-limited sliding. Both contact rules, explicit
typed cutoffs with disabled pairs, polydispersity, selected groups,
symmetric type unions, skew/unwrapped positions and periodic self contacts
are covered. Newton on and off both count three physical pairs in the
six-coordinated one-site cubic packing.

Independent checks evaluate literal 100-digit tensor equations with
independent length and force unit changes spanning 1e-200 through 1e200.
Closed isotropic and uniaxial configurations check all four coefficients
and the tangential tensor's normal-force normalization. Separate audits
retain source NaNs for zero force and a spurious finite result at an
exactly singular directional denominator. Native reports these undefined
normalizations explicitly; neither audit enters the matched error total.

Point, sphere and body NVE/NVT/NPT/Langevin trajectories preserve every
contact, sampled force and tensor exactly after midpoint continuation.
These analysis checks use radial normal-force samples and an explicitly
chosen constant tangential observation sample, independently of the
trajectory's force model.
