# Fresh-cohort scientific-tool validation

`validation.json` fingerprints the added collection, derivative, statistical
and archival tools and records 18 separate tests on Python 3.14 / NumPy 2.5.5
and Python 3.10 / NumPy 1.24.4. The standard-library execution discovers the
same 18 cases and explicitly skips their NumPy dependency. Original console
logs and their hashes are retained.

Controls cover analytic many-body derivatives, a force-discontinuous cutoff's
boundary sign under uniform radial quadrature and an analytic energy integral,
outside-cutoff affine crossings, recording invariance, complete parent/stream identities,
joint component covariance and ratio denominators, whole-interval numerical
decisions, incomplete-cohort rejection and lossless archive preservation.

These tests are separate from the four earlier 2414-case runtime matrices.
All 310 runtime modules must remain byte-identical before those matrix results
can be reused. No newly executed combined full-suite count is claimed.

The complete fresh-data reanalysis, eight deterministic source controls,
960 systematic static source observations and four coordinate movies have
their own archive verification. The earlier 72-configuration derivative
preflight and four-state cancellation diagnosis are not fresh MD or additional
independent parents. Desktop reading, exports and real Tk tests belong to the
separate GUI validation.

Run the focused tests locally from the engine checkout:

```bash
python -m unittest tests.test_copper_ensemble \
  tests.test_copper_ensemble_curvature tests.test_copper_ensemble_statistics \
  tests.test_copper_ensemble_analysis tests.test_publish_copper_ensemble -v
```
