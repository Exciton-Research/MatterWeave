# Supported-scope audit fixes

Verified 2026-11-30. All six findings from the [original audit](../scope-audit/README.md)
are addressed. This is a consolidation of supported features, not an expansion
toward complete LAMMPS parity. Original audit measurements and failure records are preserved.

## Changes and numerical evidence

- A01: Two sampled MBAR states use a bracketed count root with logarithmic
  complementary probabilities. Three or more use an adaptive-precision
  occupancy-Hessian correction to certify convergence. Unresolved numerical
  overlap fails explicitly. The original wrong answer, 0 instead of 100,
  now returns 100 with a valid convergence residual. Independent weak-overlap,
  unsampled-reference, unequal-count and iteration-budget controls pass.
- A02: All nine soft-core/Gapsys leaves preserve radial range through force
  and cell-work contractions. Uniform, typed and image controls pass in all
  three cutoff modes. Independent high-precision laws and affine energy
  differences recover finite virial and pressure even when force rounds to
  zero. The audit now records zero lost-work cases.
- A03: The source manifest includes examples, tests, all eight JSON test
  fixtures, guides and benchmark programs. The installed suite runs outside
  the checkout using tests and examples copied from the fresh source archive.
  All 308 runtime modules match the wheel, installed package and archive byte
  for byte. Generated benchmark records and external LAMMPS files are excluded.
- A04: Tests compile and pass at the declared Python floor. Summation references
  follow their documented arithmetic and independent libm/rotation oracles
  allow bounded ULP differences. Production dynamics arithmetic is preserved.
  The CI matrix covers Python 3.10/3.14 and arrays absent/present, pinning
  NumPy 1.24.4 in the minimum-runtime array job.
- A05: Cutoff caching and a certified binary interval sum avoid global rational
  denominator growth. Ambiguous rounding retries the exact sum. A forced
  fallback preserves both the complete evaluation and an incoming nonzero
  virial tally. Measured costs and practical bounds are documented in
  [reference performance](../../../docs/reference-performance.md).
- A06: The README starts with the project purpose, scope, installation and
  working CLI/API examples. The previous feature feed remains in
  [the feature catalog](../../../docs/features.md).

## Complete validation matrix

Every row passes; skipped cases require optional arrays. No MPI or accelerator
claims follow from these single-host checks.

| Python | NumPy | Execution | Tests | Skipped |
| --- | --- | --- | --- | --- |
| 3.10.12 | none | checkout | 2387 | 757 |
| 3.14.4 | none | checkout | 2387 | 757 |
| 3.10.12 | 1.24.4 | checkout | 2387 | 0 |
| 3.14.4 | none | installed wheel / archived tests | 2387 | 757 |
| 3.14.4 | 2.5.5 | installed wheel / archived tests | 2387 | 0 |

The source archive also passes the selected 23 fixture-dependent checks. CLI
quickstarts run from the installed package on both Python versions, including
an array checkpoint and resume. All 996 runtime, test and benchmark Python
files compile with Python 3.10.12. Changed files pass ASCII, permissions and
whitespace checks; the parent LAMMPS whitespace target passes. All 275 JSON
examples parse, all 578 exports exist without duplicates, and local links
across README and 318 guides resolve. The workflow YAML and shell steps
validate locally; remote CI was not executed.

## Physical compatibility and independent comparisons

The baseline installation matches all 307 modules of the pre-audit wheel
(SHA256 `e635421dd9a1fa5b43274a7a2869876f4d24800d4e74bab8ac6d30315a473bb0`).
Eighty selected saved continuations across ten feature groups match exactly
for physical arrays and serialized energies, pressure, chain, cell and model
settings. They include uniform/typed/excluded interactions, point particles,
spheres, bodies, baths and protocols. Eleven historical checkpoint versions
also continue exactly. The MBAR solver does not add checkpoint state.

The finished implementation passes 80 matched LAMMPS multistate controls
(400 source frames) plus 48 independent finite-state partition checks.
The immutable source revision is `06428256f980b63d014d81b9ad973a6141976a1b`,
with executable SHA256
`391033eb7135e04d57327b0a774984894e11e6e1f31096ddccc8f63cfebd2503`.
See `source-multistate/results.json` for the actual executable digest and
individual differences. Source maximum absolute force error is about
`5.47e-17`, and reduced-energy error about `1.67e-16`; the independent
partition maximum free-energy error is about `1.16e-11`.

## Matched-limit timing

One CPU, Python 3.14.4, NumPy 2.5.5, one BLAS/OpenMP thread, three repetitions
of three NVE steps with pressure. Initialization is excluded. Coefficients,
cutoffs, energy shifts and initial data match. Before measurements are the
original audit; corrected measurements use the finished implementation.

| Family | Particles | Before steps/s | Corrected steps/s | Speedup |
| --- | --- | --- | --- | --- |
| lj | 64 | 4.642 | 14.198 | 3.06x |
| charmm | 64 | 4.620 | 10.848 | 2.35x |
| lj | 216 | 0.586 | 3.159 | 5.39x |
| charmm | 216 | 0.587 | 2.480 | 4.23x |
| lj | 512 | 0.127 | 1.308 | 10.27x |
| charmm | 512 | 0.128 | 1.001 | 7.83x |

At 512 particles the ordinary controls still achieve about 2156 LJ and 453
CHARMM steps/s. Reference kernels remain substantially slower. These short
diagnostics are not production throughput guarantees or LAMMPS timings.
The corrected matched-limit maximum force difference is about `1.3e-15`.
Raw repeated times, environment and numerical differences are in
`performance.json`; `report.json` pairs the original and corrected results.

## Distributions and reproduction

The final wheel SHA256 is `60c125ca3f6b12caeff1dc9da963b72519ab060df8f6a7405c940148b2bb1135`.
The source archive SHA256 is `8ccab964ac35cb518baba932525f03331fd9e529e9f0c461e821bc10cee38552`.
Paths, sizes, import location and archive contents are in `distributions.json`
and `archive-contents.json`. Test logs, source comparison inputs/outputs and
baseline/corrected continuation arrays are saved alongside this record.

From a checkout with the arrays extra and generated feature checkpoints:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.scope_audit --out /tmp/mw-fixed-audit --performance
PYTHONPATH=. python3 -m benchmarks.multistate \
  --lmp build/reference-fep/lmp --out /tmp/mw-fixed-multistate
PYTHONPATH=. python3 -m benchmarks.audit_fix_continuation \
  --baseline-dir build/activation-schedule-installed --out /tmp/mw-fixed-continuation
python3 -m unittest discover -s tests
python3 -S -m unittest discover -s tests
```

Use a fresh output directory for source comparisons and exclusive checkpoint
writers. The continuation comparison requires the recorded pre-audit wheel
installation and generated feature checkpoints, which are checkout validation
resources. The package workflow builds an sdist and wheel, extracts the former,
installs the latter and copies the archived tests/examples to an isolated
directory before running the complete installed suite.
