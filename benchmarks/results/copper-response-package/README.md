# Draft distribution checks after the response study

This directory records local distribution checks after the targeted copper
response study and current documentation and papers have been committed.
The engine and desktop remain separate packages. These checks do not
create a release tag or publish a package or manuscript.

`packaging.json` identifies the source commit and distribution hashes.
It compares all 310 runtime modules with source, wheel, source archive
and the four complete matrices in `../copper-path-validation/`. Those
2414-test runtime results apply only after byte equality is established.
The ten new scientific-helper tests run from the freshly extracted
source archive outside the checkout.

Current documentation, paper sources, derived PDF figures and all four
compiled papers are compared byte for byte with the source archive.
Documentation links and executable examples are checked in the extracted
archive. Full raw observations and movies remain checkout evidence in
the scientific archive directories.

An isolated installed wheel is imported outside the checkout. The saved
CLI probes include a chain and one-step continuations of a new Mishin
1 fs checkpoint and a new unstrained universal-3 checkpoint. Each
continuation must match source output exactly and leave its input
checkpoint unchanged. These probes are outside the scientific cohort.

Sidecar packaging and closure receipts remain outside the source archive
to avoid self-checksums; this README is included. Owner-controlled author,
affiliation, funding and release-license metadata remain pending before
external submission or release. Local integrity checks do not establish
calibrated uncertainty or general material accuracy.
