# Contributing

Keep changes focused on a documented model or workflow. Read the repository's
`AGENTS.md`, the relevant model guide, and the [development checks](development.md)
before changing the implementation.

## Physics and numerical changes

For behavior modeled on LAMMPS, consult its manual and corresponding source
implementation. Record numerical conventions, parameter mappings, supported
geometry and intentional differences in the feature documentation. Add an
analytic check when one exists and a reproducible matched benchmark through
the finished implementation. Do not change a physical model or comparison
tolerance simply to remove an unfavorable result.

## Interfaces and continuation

Document public constructor arguments and JSON parameters. Test applicable
combinations with existing controls, imported inputs and checkpoints. Explain
unsupported combinations in the model guide and backend matrix. A new model
should not silently require optional dependencies for unrelated reference runs.
See [custom potentials](custom-potential.md),
[custom integration](custom-integrator.md), and [architecture](architecture.md).

## Local validation and evidence

Write public documentation for package users. Describe capabilities,
requirements, commands and limits directly. Keep research progress in the
corresponding evidence guides. Avoid unrelated project comparisons and
development-history language in installation and usage instructions.

Run the relevant tests first, then the appropriate package and documentation
checks. Complete runnable documentation examples are listed in `docs/examples.json`.
The development guide provides the full suite and archive validation commands.
Use local validation commands; this repository workflow does not require
GitHub Actions files.

Keep raw reproducible runs local unless selected as published evidence. Preserve
failed, adverse and inconclusive observations when curating a report. Record
inputs, source revisions, environments and hashes so later results are not
mistaken for a new execution of a historical study.

## Commit and release

Commit verified implementation, tests and documentation in focused changes.
Keep large generated evidence separate from implementation commits. Verify the
committed tree before pushing and do not rewrite published history.
Use confirmed project information for license and citation metadata. The
[release guide](releasing.md) describes package builds, metadata and validation.
