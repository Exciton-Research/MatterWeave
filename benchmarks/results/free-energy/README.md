# Fixed-coordinate energy perturbation validation

[Finished results](results.json) retain 120 matched source controls and 600
frames, 96 independent high-precision partition sums, and two actual source
numerical difference audits. [Geometry checks](geometry-audit.json) confirm
60 orthogonal and 60 tilted controls and 120 exact physical continuations.

LJ activation, nonlinear Morse alpha and physical charge changes cover two
temperatures, both volume choices, and supported energy shifts. The initial
build/free-energy-benchmark stopped at mismatched Coulomb softness; this
archive uses explicit matched softness and excludes unsupported source
Coulomb energy shifts. Native models and source files are unchanged.

Raw source inputs, data, dumps, screens and native observations are retained
per case. Maximum matched differences: `{"energy_error": 1.0408340855860843e-17, "force_error": 5.4643789493269423e-17, "position_error": 8.881784197001252e-16, "relative_observation_error": 6.303917285306109e-16, "velocity_error": 3.469446951953614e-18}`.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.free_energy --lmp build/reference-fep/lmp --out /tmp/free-energy-results`.

Final suite, wheel and continuation checks are recorded in
[validation.json](validation.json).

The final source and installed wheel each pass all 2,332 tests; the
standard-library run passes with 748 optional-dependency skips. Five older
Gapsys checkpoints and eleven historic checkpoints continue exactly.
All 300 package modules match source, wheel and installation. Final
artifact hashes and checks are in [validation.json](validation.json).
