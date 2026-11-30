# Free-energy analysis validation

[Finished results](results.json) retain 64 comparisons executing the original
source BAR, FEP, NTI and FDTI tools; 96 independent finite-state partition
checks; and one actual source midpoint-root audit. Every source input and
stdout/stderr file is retained. Source tool SHA-256 hashes pin the comparison.

BAR uses matched equal counts and each source tool uses its own unit
constant. Source BAR has a 1e-4 convergence target; its matched error is
bounded accordingly. Independent partition checks include unequal counts
and use the tighter native convergence target. Native integration accepts
explicit irregular grids; source comparisons use the source uniform grid.

Reproduce with `PYTHONPATH=. python3 -m benchmarks.free_energy_estimators --lammps-root .. --out /tmp/free-energy-estimator-results`.

Final suites, examples and artifact checks are in [validation.json](validation.json).

The final source and installed wheel each pass all 2,344 tests. The
standard-library run passes with 748 optional-dependency skips. Five older
Morse checkpoints and eleven historic checkpoints continue exactly. Both
executable examples match source and installation byte-for-byte. All 302
package modules match source, wheel and installation. Final artifact hashes
and checks are recorded in [validation.json](validation.json).
