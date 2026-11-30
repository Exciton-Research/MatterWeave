# Gapsys 12-6 and class-2 9-6 validation

Finished implementation results are in [results.json](results.json).
Both laws cover 200 matched source controls and 2312 frames, 198 independent high-precision checks, 6 actual source difference audits, and 126 native dynamics/protocol controls.

[Geometry audit](geometry-audit.json) confirms 100 orthogonal and 100 tilted source controls, with 356 complete checkpoint continuations. Raw source inputs, dumps, screens, native results and model parameters are retained per case. The initial build/gapsys-lj-benchmark stopped at an unsupported source zero-epsilon probe; this archive uses the corrected finished benchmark.

Maximum matched differences: `{"energy_error": 5.551115123125783e-16, "force_error": 1.2490009027033011e-15, "kinetic_error": 4.336808689942018e-18, "position_error": 8.881784197001252e-16, "pressure_error": 4.445228907190568e-18, "velocity_error": 2.7755575615628914e-17}`.

Reproduce from the package root with `PYTHONPATH=. python3 -m benchmarks.gapsys_lj --lmp build/reference-fep/lmp --out /tmp/gapsys-lj-results`.

Source and installed wheel each pass all 2,320 tests. The standard-library
run passes with 745 optional-dependency skips. Five older class-2 checkpoints
preserve every compared field byte-for-byte; eleven historic checkpoints
continue exactly. Both LJ model point/body CLI outputs match per backend and
retain exact deleted-input continuation and current YAML geometry. All 298
Python modules match source, wheel and installation. Artifact hashes and
final checks are recorded in [validation.json](validation.json).

An extreme-scale stationary-force correction and its final packaged
validation are retained in [stationary-followup](stationary-followup/README.md).
