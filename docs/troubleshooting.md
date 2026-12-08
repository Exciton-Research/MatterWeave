# Troubleshooting

Start with a small input and the [backend support matrix](support-matrix.md).
Retain the original input, command, full error output and environment when
investigating a failure.

## Missing optional dependencies

The reference engine uses the standard library. Checkpoints, array dynamics,
NVT, NPT and staged protocols require NumPy. Install the arrays extra into the
Python environment that runs the command, following the
[installation guide](installation.md). The engine does not install dependencies
during a simulation. Matplotlib and browser-testing tools have separate uses
and are not required by the reference engine.

## Unsupported backend combinations

NPT, NVT, built-in integrators and staged run files select NumPy by default.
Forcing `--backend python` on those inputs is rejected. A registered model
does not imply arbitrary combinations of constraints, geometry or controls.
Read the model guide linked from [native coverage](native-coverage.md) before
changing settings to suppress an error.

## Missing input and parameter files

Imported coordinates and potential files are resolved relative to the JSON
input directory. Check the actual input location and the referenced paths.
Seven many-body examples use upstream parameter tables from the workspace's
`lammps/potentials/` checkout. A standalone engine checkout must provide those
files and adjust the explicit example paths. The
[system campaign](system-campaign.md) records the earlier relocation failures
and the corrected paths.

## Restart and output problems

A coordinate trajectory is not a physical-phase checkpoint. Use the array
checkpoint and `--resume` for supported continuation. A restart uses its saved
timestep. Keep inputs, imported parameters, source checkpoints and new output
paths separate. The browser workbench requires a fresh output directory so
that a new calculation does not overwrite an earlier result.
See [checkpoints](large-systems.md) and [run files](run-files.md).

## Numerical instability and unexpected results

Check units, overlaps, cutoff and cell constraints, topology, interaction
coefficients and timestep. Separate the supplied target temperature from the
measured kinetic temperature. Examine energy, force and pressure conventions
before comparing two engines. A simulation that finishes is not evidence of
equilibration. Use the [validation guide](validation.md) to choose analytic,
matched-source and sampling checks appropriate to the question.

## Workbench and rendering

Check the exact loopback address printed by the server. Closing a browser tab
does not stop the Python process. Use its terminal to stop the server and
request a cooperative simulation stop. For WebGL problems, the workbench
supports a Canvas fallback. The [workbench guide](workbench.md) documents
rendering limits, recorded-frame behavior and development origins.

## Reporting a reproducible problem

Provide the engine and GUI revisions, Python and NumPy versions, the smallest
reproducing input, parameter-file hashes, command, full output, and the expected
observable or reference. Explain whether the issue is an installation failure,
numerical disagreement, continuation mismatch or sampling question. The
[development guide](development.md) describes local test logs and per-module
deadlines.
