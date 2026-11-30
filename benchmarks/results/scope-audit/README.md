# MatterWeave supported-scope audit

Audit date: 2026-11-30. Production implementations were not changed.

Follow-up: all six findings are addressed. The [completed fix verification](../audit-fixes/README.md) records the corrected implementation and full validation matrix.

The audit found two numerical correctness defects and four consolidation gaps. The source remains byte-identical to all 307 modules in the previously tested wheel. Passing normal-scale tests did not expose the new adversarial cases.

## Checks and boundaries

- All 272 registered styles are exported; all 578 public exports exist and are unique.
- All 275 shipped JSON examples parse with NumPy 2.5.5.
- Local links resolve across README and 316 Markdown guides.
- All 307 production modules compile on Python 3.10.12.
- A fresh 37-test Python 3.14 focused run passes.
- The full Python 3.10 standard-library run fails with three assertions and one test-module import error.
- An unpacked-sdist run fails one of three selected tests because a bundled example is absent.
- The complete earlier 2379-case NumPy suite was not repeated; this audit checks new failure modes.

These checks do not establish correctness of every physical combination. MPI/multi-host execution, accelerators and minimum NumPy versions were not tested.

## Findings

### A01 [P1] MBAR can silently report a wrong converged solution

Location: `matterweave/multistate.py:87`.

For u=((0,0),(1000,-800)) and counts=(1,1), MBAR returns f1=0 in one iteration with residual=0; both the exact two-state solution and stable BAR give 100.

Action: Use a conditioning-aware convergence method or explicitly reject unresolved overlap. Add this analytic case and multi-state weak-overlap cases before trusting returned convergence.

### A02 [P2] Premature radial-force rounding loses finite virial and pressure

Location: `matterweave/softcore_lj.py:99`.

All nine soft-core/Gapsys leaves and typed/image representatives return zero xx virial in the saved controls, although exact dimensional formulas and affine energy differences are nonzero and finite. Coulomb at r=1e200 gives energy=1e-200, radial force rounding to zero, and expected xx virial=1e-200; the finite-volume fixture has expected pxx=2.5e-201 but reports zero.

Action: Retain sufficient range through independent force and virial contractions, or explicitly reject unsupported cases. Test affine work across all siblings, typed tables and images.

### A03 [P2] Source distribution includes tests without their required examples

Location: `pyproject.toml:19`.

The setuptools 78.1.1 sdist contains 307 runtime modules and 341 test files, but zero docs/examples/benchmark files and no tests package initializer. Unpacking it and running test_native_runfile.py gives one failure out of three because examples/native-charged-chain.json is missing.

Action: Define an explicit source-archive manifest. Include required internal test fixtures and intended docs/examples, or omit development tests and document the checkout requirement. Add an unpacked-sdist test gate.

### A04 [P2] The verification suite does not pass on the declared Python 3.10 floor

Location: `tests/test_lifted_image_exclusions.py:35`.

Python 3.10.12 without site-packages ran 2373 discovered entries, with 755 skips, three failures and one import error. A starred subscript prevents one seven-test module from loading. Three other assertions assume newer summation or rounding. All 307 production modules compile under 3.10.

Action: Keep tests valid at the declared floor, replace summation-dependent exact oracles with sound independent expectations, and run a supported-version matrix. This audit does not establish a production syntax incompatibility.

### A05 [P2] New high-precision reference paths have a substantial practical throughput gap

Location: `matterweave/softcore_lj.py:93`.

At 512 particles, three-step, three-repeat matched activation-one measurements give about 0.127 soft-core LJ steps/s versus 2149 optimized ordinary LJ steps/s, and 0.128 soft-core CHARMM steps/s versus 467 ordinary CHARMM steps/s. Force errors are at most about 1.3e-15 across these runs. Exact fractional arithmetic dominates the profile; pressure adds about 2.8x at 64 particles.

Action: State per-feature reference/optimized backend expectations and practical sizes. Prioritize guarded ordinary-range kernels, bounded accumulation cost, neighbor reuse and cutoff caching while preserving the validated limiting cases.

### A06 [P3] README onboarding is buried below the feature feed

Location: `README.md:512`.

The project explanation starts at line 512 and installation at line 750. Local links across README and 316 guides resolve, but the entry point makes the supported scope and first working run hard to find.

Action: Put project purpose, support/backend boundaries, installation and a short working example first; move the detailed feature feed into a linked index.

## Matched-limit performance

A single CPU, Python 3.14.4, NumPy 2.5.5, one BLAS/OpenMP thread, three repeats of three timed NVE steps with pressure. Initialization is excluded. Ordinary and activation-one soft-core models use matched coefficients, energy shifts and cutoffs. Both trajectories are evaluated on the same initial data. These are short diagnostic measurements, not LAMMPS timings or production throughput guarantees.

| Family | Particles | Ordinary steps/s | Soft-core steps/s | Time ratio |
| --- | --- | --- | --- | --- |
| lj | 64 | 7923.909 | 4.642 | 1707.2 |
| charmm | 64 | 2343.069 | 4.620 | 507.1 |
| lj | 216 | 4210.827 | 0.586 | 7188.4 |
| charmm | 216 | 959.785 | 0.587 | 1635.1 |
| lj | 512 | 2149.339 | 0.127 | 16871.1 |
| charmm | 512 | 466.503 | 0.128 | 3651.8 |

Raw times and force/energy/pressure differences are in `performance.json`. The pressure-on/off control is in `pressure-cost.json`; its profile is in `logs/profile.log`. The source archive layout is saved in `sdist-manifest.txt`.

## Reproduction

With the arrays extra installed, run from the package root:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.scope_audit --out /tmp/mw-scope-audit --performance
python3.10 -S -m unittest discover -s tests
```

To reproduce the archive failure, build an sdist with `setuptools.build_meta.build_sdist`, unpack it and run `python3 -m unittest discover -s tests -p test_native_runfile.py` from the unpacked root with NumPy installed.

The audit command records known defects without changing implementations; an exit code of zero means the diagnostic collection completed, not that its findings are resolved. `audit.json` records the numerical cases and source hashes. `report.json` contains priorities, actions and coverage limits.

## Follow-up order

Correct MBAR convergence and dimensional virial handling first. Then repair the Python support-floor and source-distribution checks, add automatic package validation, optimize the measured kernels and simplify onboarding. No new physics family is needed to address these findings.

## Fix verification

This directory preserves the original audit and its failure evidence. The
[follow-up record](../audit-fixes/README.md) describes the fixes and their
validation; original numbers above are historical audit results.
