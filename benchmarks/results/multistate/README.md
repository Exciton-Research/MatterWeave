# Multistate energy and MBAR validation

[Finished results](results.json) retain 80 matched source multistate controls
and 400 frames, plus 48 independently enumerable two-to-four-state partition
functions. [Geometry/grid checks](geometry-grid-audit.json) confirm 40
orthogonal and 40 tilted controls, 40 compact uniform and 40 explicit
nonuniform grids, and 80 exact physical checkpoint continuations.

The initial build/multistate-benchmark used uniform explicit grids. This
archive uses genuinely nonuniform explicit grids. Raw source input/data,
owner dumps, screens and native observations are retained per case.

Maximum matched differences: `{"energy_error": 1.0408340855860843e-17, "force_error": 5.4643789493269423e-17, "position_error": 8.881784197001252e-16, "reduced_energy_error": 1.6653345369377348e-16, "velocity_error": 3.469446951953614e-18}`.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.multistate --lmp build/reference-fep/lmp --out /tmp/multistate-results`.

Final suites, examples and artifact checks are in [validation.json](validation.json).

The final source and installed wheel each pass all 2,344 tests. The
standard-library run passes with 748 optional-dependency skips. Five older
Morse checkpoints and eleven historic checkpoints continue exactly. Both
executable examples match source and installation byte-for-byte. All 302
package modules match source, wheel and installation. Final artifact hashes
and checks are recorded in [validation.json](validation.json).
