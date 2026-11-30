# UF3 validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), ML-UF3 enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.uf3 --lmp /path/to/lmp --out /tmp/uf3-results \
  --nb-file /path/to/lammps/potentials/Nb.uf3
```

[Results](results.json) retain 90 matched source controls, 378 source
frames and 72 exact native continuations. Model files, coordinate data,
input decks, dumps, raw thermo and midpoint checkpoints are retained.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Force | 2.22e-13 |
| Potential energy | 1.14e-12 |
| Pressure tensor | 3.83e-14 |

Controls cover body orders 2/3, uniform/nonuniform knots, single elements
and alloys, asymmetric heterogeneous tensors, NVE/NVT/NPT, interior knots,
domain approaches, periodic winding, one-atom primitive cells, and the
supplied Nb potential in two small periodic cells. The Nb file hash is
recorded. Only source metal pressure is converted to energy/volume with
`1602176.5`; no energy or force correction is applied. The source's cached
power-polynomial arithmetic and native Cox recursion have different
roundoff, particularly near spline tails.

Twenty-five independent controls compare native results to 80-digit de
Boor spline evaluation, derivative coefficient arrays, and complete
directed real-space lattice sums; maximum absolute error is `7.11e-15`.
They include the actual Nb pair and tensor coefficients. Unit tests also
check the closed Bernstein polynomial limit, tensor axis exchange,
Cartesian gradients, all nine cell deformations, partial periodicity,
NULL exclusions and particle-type aliases. Forty-eight additional native
point/sphere/body ensembles cover four baths including Langevin, all with
exact continuation. Four NVE refinement series have drift ratios between
`3.99` and `4.01`.

See [equations, input conventions and restrictions](../../../docs/uf3.md).
