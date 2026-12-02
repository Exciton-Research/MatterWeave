# Targeted scientific-helper validation

`validation.json` records nine focused tests executed with Python 3.14 and
NumPy 2.5.5, and Python 3.10 and NumPy 1.24.4. The separate standard-library
execution discovers the same nine cases and explicitly skips their NumPy
dependency. All three original console logs and their hashes are retained.

The tests cover analytic many-body energy derivatives, the negative
canonical stress covariance, the full stress-tensor transformation,
parent/window design, optional scheduling within the unchanged plan,
and rejection of incomplete cohorts and static configurations.

The report fingerprints the tested helpers and confirms byte equality of
all 310 runtime modules with `../copper-path-validation/validation.json`.
The earlier four full matrices each contain 2414 cases; their results are
reused only for that identical runtime. The new nine tests are separate
executions, not a newly executed combined full suite. The fresh source
distribution runs the same nine tests again outside the checkout, as
recorded in `../copper-response-package/`.
