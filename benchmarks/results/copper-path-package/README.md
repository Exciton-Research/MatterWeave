# Draft package and evidence closure

This directory records the final draft-distribution check after the
544-pair copper follow-up study and its current papers were committed.
The engine and desktop remain separate packages. No release tag or
external publication is created by these checks.

`packaging.json` identifies the exact source commit and distribution
hashes. All 310 engine modules are compared byte for byte with the
source, wheel, source archive and four completed test matrices recorded
in `../copper-path-validation/`. The complete isolated installed test
matrix contains 2414 tests; the final package check reuses that result
only after verifying identical runtime bytes.

The source archive includes current documentation, paper sources,
derived PDF figures and four compiled papers. Their bytes are compared
with the committed checkout. The archive is extracted outside the
checkout and its local documentation links checked there. Full raw
observations and movies remain checkout evidence in `../copper-path/`
and `../copper-confirmation/`.

The final wheel is installed in an isolated directory and imported
outside the checkout. `installed-cli.log` records a short chain probe;
`installed-eam-continuation.log` records one step resumed from the new
1372-atom NPT checkpoint, with its original bytes checked unchanged.
This probe is separate from the registered scientific cohort.

`closure.json` connects current paper, archive, full-test, desktop and
package receipts after their committed blob bytes have been verified.
It checks both actual desktop comparison examples, current GUI module
hashes, unchanged force/integration files, and the parent tracked tree.
It excludes itself to avoid a self-checksum. Package sidecars also remain
outside the source archive; this explanatory README is included.

These are local reproducibility and integrity checks, without a claim of
calibrated uncertainty, equilibration or general material accuracy.
Owner-controlled author, affiliation, funding and release-license metadata
remain pending before external submission or release.
