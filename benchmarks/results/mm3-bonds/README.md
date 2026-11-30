# MM3 bond validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), YAFF enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mm3_bonds --lmp /path/to/lmp --out /tmp/mm3-bond-results
```

[Results](results.json) retain 67 matched source controls, 247 source
frames, 39 exact native continuations and one separate overlap audit.
Coordinate/coefficient data, input decks, dumps, raw thermo and midpoint
checkpoints are retained.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position / Angstrom length | 3.56e-15 |
| Force * Angstrom length | 9.24e-14 |
| Potential energy | 7.11e-14 |
| Pressure tensor * volume | 1.53e-13 |

Controls cover positive/negative/zero stiffness, signed/zero reference,
compression/stretching, equilibrium, periodic winding and NVE/NVT/NPT.
Static controls exercise LJ, real, metal, SI, CGS and electron conventions
with each source Angstrom conversion. Source pressure is converted to
energy/volume. Errors use force times Angstrom and pressure times volume
so physically different length units can be compared. No energy or force
correction is applied.

There are 315 independent 100-digit dimensional polynomial and derivative
checks, including Angstrom lengths `1e-150` and `1e150`; maximum scaled
error is `6.63e-16`. Unit tests check Cartesian gradients and all nine
cell changes, arbitrary particle IDs, typed imports, automatic molecular
exclusions, and continuation after original sources are deleted.
Twenty-four native point/sphere/body controls include Langevin, all with
exact continuation. Two NVE energy-drift series have ratios between
`4.0000` and `4.0001`.

At overlapping centers with ordinary nonzero reference, source reports
energy `5.4847296` and sets force zero. The independent one-sided radial
force is `15.853632`, so this geometry has a Cartesian cusp. Native rejects
it explicitly. Defined zero-stiffness and zero-reference overlap limits
remain supported.

See [equations, length conversion and source conventions](../../../docs/mm3-bonds.md).
