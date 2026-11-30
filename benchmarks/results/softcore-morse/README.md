# Soft-core Morse validation

[Finished results](results.json) retain 156 matched source controls and 1884 frames,
101 independent high-precision laws and activation derivatives, four actual
source numerical difference audits, and 63 native dynamics/protocol controls.
[Geometry checks](geometry-audit.json) confirm 78 orthogonal and 78 tilted
controls and 234 exact physical continuations. Raw source inputs, data,
dumps, screens, native results, models and checkpoints are retained per case.

The initial build/softcore-morse-benchmark stopped before primitive images
because its process loaded the old image allowlist. This archive uses the
finished registration and complete benchmark.

Maximum matched differences: `{"energy_error": 4.440892098500626e-16, "force_error": 2.7755575615628914e-16, "kinetic_error": 4.336808689942018e-18, "position_error": 8.881784197001252e-16, "pressure_error": 3.469446951953614e-18, "velocity_error": 8.673617379884035e-18}`.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.softcore_morse --lmp build/reference-fep/lmp --out /tmp/softcore-morse-results`.

Final packaged command-line checks are retained in final-cli; the earlier
cli folder preserves the pre-stationary-fix wheel. Both point and body
outputs preserve exact deleted-input continuation. Final geometry is in
[final-cli-geometry.json](final-cli-geometry.json); suite and artifact
checks are recorded in [validation.json](validation.json).

The final source and installed wheel each pass all 2,332 tests; the
standard-library run passes with 748 optional-dependency skips. Five older
Gapsys checkpoints and eleven historic checkpoints continue exactly.
All 300 package modules match source, wheel and installation. Final
artifact hashes and checks are in [validation.json](validation.json).
