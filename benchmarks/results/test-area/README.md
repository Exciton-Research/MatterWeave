# Test-area work validation

[Finished results](results.json) retain 84 matched source controls and 420
frames, 108 independent harmonic area-work/tension checks, and four actual
source difference audits. All three cell faces, expansion/compression, two
temperatures, supported energy shifts, charges and bonded terms are covered.
Every matched trajectory has an exact physical checkpoint continuation.

Tilted audits reproduce the source fixed-tilt geometry separately and
contrast it with native whole-lattice-vector scaling and physical face area.
A separate large compression records a pair omitted by the frozen source
neighbor candidates. Raw source input/data, owner dumps, screens, native
observations and physical checkpoints are retained per case.

Maximum matched differences: `{"energy_error": 2.220446049250313e-16, "force_error": 2.220446049250313e-16, "observation_error": 8.881784197001252e-16, "position_error": 0.0, "velocity_error": 0.0}`.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.test_area --lmp build/reference-fep/lmp --out /tmp/test-area-results`.

Final suites, examples and artifact checks are in [validation.json](validation.json).

Source and installed wheel each pass all 2,349 tests; the standard-library
run passes with 749 optional-dependency skips. Five older Morse checkpoints
and eleven historic checkpoints continue exactly. The executable example
is byte-identical between source and installation. All 303 package modules
match source, wheel and installation. Final hashes and checks are recorded
in [validation.json](validation.json).
