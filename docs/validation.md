# Validation and reproducible results

The [four-family physics campaign](package-physics.md) studies physical
observables with independent seeded runs, deterministic controls, and explicit
sampling limits. It complements the short bundled-configuration sweep below.

The [broad bundled-system campaign](system-campaign.md) exercises 277 example
configurations through short CLI runs and checkpoint continuations. All pass
after seven external parameter paths are repaired; the initial failures are
retained. The report separates 239 Python/NumPy comparisons from 38 array-only
inputs and does not treat short execution as material validation.

The [fixed precision and refined-salt follow-up](materials-followup-results.md)
adds fresh fluid, polymer and silicon sampling, actual refined salt thermal
continuations and independent long source-grid controls. Numerical agreement,
practical sampling intervals and experimental model accuracy remain distinct.

MatterWeave uses analytic controls, differential checks, matched LAMMPS
calculations and continuation tests. These answer different questions.
Keep the distinction when evaluating a new model or publishing results.

| Check | What it tests | What it does not establish |
| --- | --- | --- |
| Analytic configurations | A known force, energy, partition function or limit | General sampling or material accuracy |
| Energy and cell derivatives | Conservative force and virial consistency for the tested perturbation | Agreement with an external force-field convention |
| Matched LAMMPS calculation | Agreement under explicitly matched inputs | Complete LAMMPS parity or all possible configurations |
| Exact continuation | Preservation of supported physical phase in the tested environment | Identical floating-point behavior across environments |
| Installed-package tests | Runtime modules and required archived fixtures work outside the checkout | Remote CI completion or MPI cluster behavior |
| Performance measurement | Cost for the recorded model, system and environment | Throughput for another model, host or production duration |

The [studied-system guide](studied-systems.md) maps the completed material
campaigns to their conditions and observations. The
[fresh-material study](materials-campaign-results.md) adds argon-scaled fluid,
silicon and molten NaCl, together with refined-water and fresh longer-polymer
sampling. It retains all 92 thermal trajectories, physical references and
declared practical comparisons separately from numerical-control outcomes.

## Frozen explicit NumPy soft-core validation

The added NumPy model has a separate
[validation record](../benchmarks/results/softcore-numpy/validation.json):
2,398 tests pass on Python 3.10 with NumPy 1.24.4 and in an isolated installed
Python 3.14 wheel with NumPy 2.5.5. A Python 3.14 standard-library run passes
with 764 optional-dependency skips. The record identifies all 309 runtime
modules at its recorded source commit and the tested wheel digest. The
subsequent EAM extension has 310 runtime modules and separate validation;
these earlier complete-suite counts describe the frozen soft-core snapshot.

Thirty-two matched LAMMPS controls cover 352 frames. Four new continuation
cases preserve the selected standalone or scheduled kernel, with and without
Langevin forces. The 80 original reference continuations still preserve all
511 blocks byte for byte. See [kernel conventions](softcore-numpy.md).

The [interacting-fluid study](fluid-free-energy.md) separately examines
sampling, local structure, overlap and independent-replica uncertainty.
Its physical conclusions are not implied by package tests.

The [fixed fresh-seed follow-up](fluid-confirmation.md) records all 192
trajectories, including the unresolved small-system precision gain and
eight large-system coarse default-initialization mismatches. Negative
independent checks remain explicit in the scientific records; they are
not converted into passing checks by changing tolerances. Numerical
analysis, sampling uncertainty and physical accuracy remain separate.

The later [thermal controls](thermal-followup.md) retain 48 longer runs and
continuation of the exact three offset-producing trajectories. The
[paired bridge refinement](bridge-refinement.md) retains the eleven-state
experiment, an explicitly adaptive fifteen-state expansion, exact replay
checks and all nested coarse independent-analysis mismatches. The
[copper study](copper-elasticity.md) adds 94 matched static configurations,
derivative-route convergence and experimental temperature context under one
fitted material potential. These are additional scoped scientific studies,
not replacements for the original failed checks or blanket model validation.

The [finite-temperature copper study](copper-temperature.md) retains 16 NPT roots and 108 paired NVT branches per implementation, all 16 short deterministic source controls, six timestep pairs and six isolated timing pairs. Complete scalar reanalysis and recorded-video/checkpoint checks are archived with the data. The material comparisons retain independent-root uncertainty, strain/size/window sensitivity and experimental response conventions. These observations exercise the same recorded physics runtime; archive integrity is distinct from physical accuracy.

## EAM and momentum-controlled copper extension

The [EAM validation record](../benchmarks/results/copper-eam-validation/README.md)
separately identifies all 310 current runtime modules, focused source and
isolated installed-wheel checks, Python 3.10/3.14 coverage, documentation
examples and desktop checks. These focused runs do not replace the earlier
frozen complete-suite counts above.

The subsequent [complete local matrices](../benchmarks/results/copper-path-validation/README.md)
pass all 2,414 then-current tests on Python 3.14 with NumPy 2.5.5, Python 3.10
with NumPy 1.24.4, and an isolated installed Python 3.14 wheel. The
standard-library matrix discovers the same cases and passes with 778 optional
skips. Every module log is retained. The first Python 3.10 deadline was too
short for the neural-image module; its passing diagnostic and the complete
600-second matrix remain alongside that original timeout. No numerical
tolerance was changed. The test helper import correction affects tests,
while all physics files match the experiment producer.

The [targeted copper response study](copper-response.md) adds ten separate
scientific-helper tests: analytic many-body energy curvature, the canonical
covariance sign, the full stress-tensor transformation, parent/window design,
and rejection of incomplete production and oracle cohorts. All ten pass
on Python 3.14/NumPy 2.5.5 and Python 3.10/NumPy 1.24.4; without NumPy they
are explicitly skipped. The earlier full matrices remain applicable to
the identical 310 runtime modules. This separates the earlier 2,414-test
execution from the newly executed helper tests rather than claiming a new
combined full-suite run.
The three focused execution logs and helper fingerprints are retained in
the [scientific-helper validation record](../benchmarks/results/copper-response-validation/README.md).

The [fresh common-window confirmation](copper-ensemble.md) adds 18 separate
scientific-tool tests on those two Python/NumPy environments, with explicit
NumPy skips in the standard-library execution. They include analytic
cutoff-boundary controls, recording invariance, paired component covariance,
whole-interval numerical decisions and complete-cohort archival gates. The
[fresh validation record](../benchmarks/results/copper-ensemble-validation/README.md)
retains both executions and the unchanged-runtime comparison. Complete raw-data
reanalysis, 960 source energy/virial evaluations and four recorded-coordinate
movies have separate receipts. The four-state cancellation diagnosis and
72-configuration preflight reuse earlier configurations; they add no independent
parents. Exact tiny-difference reanalysis uses the recorded numerical environment.

The [copper confirmation](copper-confirmation.md) retains 396 trajectories
per implementation, eight independent parents per condition, fixed-volume
warm controls and four coordinate movies. Twelve deterministic matched
controls pass the prescribed 1e-8 absolute limits; their worst observed
field difference is 9.46e-11. Checkpoint continuations are exact in the
recorded environment. These implementation checks are separate from the
finite-temperature replica uncertainty and physical model discrepancy.

The production archive records its original 310-module runtime. A subsequent
EAM run-file parser correction accepts the validated backend selector;
only `runfile.py` differs in the final runtime inventory. Force and
integration code match the production fingerprints. The validation record
makes this distinction explicit instead of attributing old results to
changed source files.

## Historical audited snapshot

The [2026-11-30 audit-fix record](../benchmarks/results/audit-fixes/README.md)
contains five passing complete-suite runs with 2,387 discovered tests each.
The NumPy runs execute all cases; standard-library runs skip 757 optional
array cases. Python 3.10.12 with NumPy 1.24.4 and Python 3.14.4 with NumPy
2.5.5 both pass. Installed-wheel tests use tests and examples extracted from
a fresh source archive in a directory outside the checkout.

The same snapshot records 80 matched LAMMPS multistate controls, comprising
400 source frames, and 48 independent finite-state MBAR partition checks.
Eighty selected pre-audit continuations preserve all 511 compared physical
arrays and metadata blocks byte for byte. Eleven historical checkpoint
cases also continue exactly. These counts describe that frozen snapshot;
later documentation changes do not retroactively change its evidence.

The [original audit](../benchmarks/results/scope-audit/README.md) preserves
the failure cases that motivated the corrections. The follow-up retains
both before and after performance measurements. Raw JSON results and logs
are more precise than rounded values in narrative summaries.

## Reproduce the checks

Run the full suite in an environment with the optional features you use:

```sh
python3 -m unittest discover -s tests
```

From a checkout, exclude site-packages to test the standard-library path:

```sh
python3 -S -m unittest discover -s tests
```

This source-only check is separate from installing a wheel. The local package
driver builds both distributions, extracts tests and fixtures from the
source archive, then tests the installed wheel outside the checkout.
External LAMMPS files and generated benchmark records are checkout resources;
see [archive contents](installation.md#source-archives-and-package-validation).

A module-isolated run can bound each module's elapsed time and retain all
logs and statuses:

```sh
python3 devtools/test_suite.py --out build/tests-complete --workers 4 --timeout 600
```

A failed, incomplete or timed-out module makes the complete result fail.
See [development checks](development.md#complete-test-matrix-with-per-module-deadlines)
for the standard-library variant and recorded runtime inventory.

For the focused numerical audit and matched-limit timings:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.scope_audit --out /tmp/mw-validation --performance
```

The collector records diagnostic values. Exit status zero means collection
completed; inspect MBAR errors and lost-work flags as well as process status.
Its historical `update_residual` JSON field contains the solver's current
convergence residual; see [its interpretation](multistate.md).

To rerun the matched multistate comparison, supply a compatible LAMMPS build
with the documented FEP, MOLECULE and KSPACE support:

```sh
PYTHONPATH=. python3 -m benchmarks.multistate \
  --lmp build/reference-fep/lmp --out /tmp/mw-multistate-validation
```

The saved record identifies the exact source revision and executable hash.
Use a fresh output directory. A differently configured executable is a new
comparison and should retain its own provenance.

## Record a scientific calculation

Save the input and all coefficients, model conventions, initial state,
random seeds and applicable generator state, timestep and controls,
dependencies, hardware/worker configuration, checkpoints and analysis code.
State which observations were timed and whether startup, initialization,
output and neighbor rebuilding were included.

Before interpreting a thermodynamic estimate, assess equilibration, time
correlation and uncertainty independently of solver residuals. Before
interpreting a material prediction, justify the physical model independently
of software agreement. The [paper draft](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md) maps each of its
reported numerical claims to the saved evidence and states the remaining
limits.
