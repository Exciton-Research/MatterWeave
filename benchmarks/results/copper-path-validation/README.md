# Complete local validation for the copper follow-up

All four matrices discover 2414 tests in 346 modules:

| Execution | Python | NumPy | Result |
| --- | --- | --- | --- |
| Source | 3.14.4 | 2.5.5 | All 2414 pass |
| Source | 3.10.12 | 1.24.4 | All 2414 pass |
| Installed wheel outside checkout | 3.14.4 | 2.5.5 | All 2414 pass |
| Standard library, child processes also use -S | 3.14.4 | absent | Pass; 778 optional skips |

Each execution directory contains its original `results.json` and every
module log in `logs.tar.gz`. Individual log hashes in the result file apply
to the decompressed tar members. Module deadlines terminate that module's
process group; a failed, incomplete or timed-out run cannot pass the matrix.
`validation.json` identifies all 310 runtime module hashes and all four runs.

The original 180-second Python 3.10 run retained a timeout in the six-test
neural-image module. A diagnostic run completed all six tests in 253 seconds
without an assertion failure; the final complete matrix uses a 600-second
module deadline. Both original and follow-up records remain in `additional/`.
The first module-isolated source run also exposed a test helper imported
without its package name; the corrected import and its original failure are
retained. No numerical tolerance was relaxed.

The installed check verifies every wheel module against source and extracts
test/example fixtures from the source archive. Its runtime import path lies
outside the checkout. The recorded fixture-archive checksum identifies that
test input, built before final experiment and validation metadata; it does
not claim a final release archive containing its own checksum.

The GUI records include 26 tests with five desktop skips in the headless run,
then all five real Tk tests. These are 26 distinct executed tests, not 31
independent cases. Paired-result arithmetic also passes Python 3.10 checks.
A real eight-parent pressure comparison is checked independently against
all original CSV observations, with its screenshot and data hashes retained.

Repeat the full matrix from a checkout with:

```sh
python3 devtools/test_suite.py --out build/local-complete --workers 4 --timeout 600
```

For a standard-library run, exclude optional dependency paths and invoke the
same command with `python3 -S`. Both the parent and every test subprocess
then use -S. Use a fresh output directory and inspect the full result JSON.
Core local style/documentation checks also remain required before commits;
no GitHub Actions workflow is created.

Complete unit-test validation is separate from model accuracy, statistical
coverage, equilibration and cluster/platform coverage. The frozen 309-module
2398-test record remains a separate historical snapshot. The new runtime
fingerprints match the copper follow-up producer; no physics code changed
during its collection.
