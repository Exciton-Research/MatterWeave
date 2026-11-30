# Screened soft-core real-space Coulomb validation

[Finished results](results.json) retain 324 matched source controls and 4,068
frames, 99 independent high-precision kernels/activation derivatives, five
actual source numerical audits, and 81 charged native ensemble/protocol
controls. [Geometry checks](geometry-audit.json) confirm 162 orthogonal and
162 tilted source controls and 420 exact physical continuations.

Source uses its polynomial erfc approximation; native uses the true stable
screened kernels. Observed source differences are reported separately from
the independent derivative checks. Uniform/typed molecular weights include
zero, with separate LJ overlays, reciprocal-Ewald compositions and primitive
image sums versus source supercells. Inputs, data, source dumps/screens,
native results, models and checkpoints are retained per case.

Maximum matched differences (pressure includes the explicitly stated background correction): `{"energy_error": 2.7755228129699994e-08, "force_error": 1.0516571138236008e-08, "kinetic_error": 3.914820724537638e-12, "position_error": 3.199218667759851e-12, "pressure_error": 4.344527734665088e-10, "raw_pressure_error": 1.8938109474414774e-07, "velocity_error": 1.3322053182829308e-10}`.

The initial build/softcore-ewald-benchmark stopped at an incorrect source
kspace option. This archive uses the completed benchmark with source
kmax/ewald and the explicit reciprocal convergence setting.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.softcore_ewald_real --lmp build/reference-fep/lmp --out /tmp/softcore-ewald-results`.

Final suite, CLI, artifact and continuation checks are in [validation.json](validation.json).

[Background pressure audit](background-pressure-audit.json) independently
differentiates actual source Ewald energies under volume changes. Source
omits the uniform-background diagonal pressure; native includes it. Raw
source pressures are retained. Matched pressure errors add the analytic
background term; raw differences are reported separately.

Source and installed wheel each pass all 2,361 tests; the standard-library
run passes with 751 optional-dependency skips. Five older Morse checkpoints
and eleven historic checkpoints continue exactly. Charged point/body CLI
outputs preserve exact deleted-input continuation, sampled YAML geometry
and source/installed bytes per backend. All 305 package modules match source,
wheel and installation. Final artifact hashes and checks are recorded in
[validation.json](validation.json).
