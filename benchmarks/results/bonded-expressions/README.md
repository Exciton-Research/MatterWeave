# User-defined bonded expression validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with LEPTON:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bonded_expressions --lmp /path/to/lmp \
  --out /tmp/bonded-expression-results
```

[Results](results.json) retain 41 source controls, 425 frames and
60 exact continuations. Each source directory has a portable `in.run`,
complete coefficient data, atom dump and thermodynamic JSON. Dynamics
directories also include native midpoint checkpoints. Copied decks run
independently; no source code is changed.

Controls cover bond/angle/torsion formulas, both energy offset modes,
reference displacements, named parameters, negative coordinate origins,
both torsion handednesses, static coordinates and NVE/NVT/NPT. Source
data formulas omit whitespace to suit its coefficient-section parser;
native quoted-whitespace import is covered separately by unit tests.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 1.12e-16 |
| Force | 2.14e-14 |
| Potential energy | 2.49e-14 |
| Kinetic energy | 2.17e-17 |
| Pressure component | 1.73e-17 |
| Cell vector | 0 |

Five independent coordinate controls check closed bond/angle/torsion
energies and signed endpoint work within `2.23e-16`. They explicitly
check that negative signed torsions become source angles in `0..2*pi`.
NVE refinement ratios range from `3.9999990` to `4.0000216`.

All 24 source trajectories and 36 additional point/sphere/ellipsoid bath
controls continue exactly. Tests also cover all Cartesian/nine affine
derivatives, periodic molecular images, malformed and domain-invalid
formulas, constants, collinear limits, quoted imports and deleted-file
protocol continuation. The mixed bonded/contact benchmark now includes
these three expression models as well.

[Syntax, source coordinates, offsets, import and references](../../../docs/bonded-expressions.md).
