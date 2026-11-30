# Extended bending validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with EXTRA-MOLECULE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.angle_extensions --lmp /path/to/lmp \
  --out /tmp/bending-extension-results
```

[Results](results.json) retain 104 controls, 488 source frames and
72 exact continuations. Every source directory contains a portable
`in.run`, complete data, dump, thermodynamic JSON and independent
correction metadata. Dynamics cases also contain native checkpoints.
Copied decks run independently. No source files are changed.

Matched NVE/NVT/NPT runs cover all four laws, imported coefficients and
exponential shapes `2,-3,-.0005,0,.0005`. Static periodic controls cover
both signs, multiplicities 1 through 6, and five angles each, including
straight and folded limits.

| Observable | Ordinary branches | Small exponential expansion, raw |
| --- | ---: | ---: |
| Position | 4.00e-15 | 3.16e-14 |
| Velocity | 6.60e-17 | 7.79e-12 |
| Force | 4.98e-14 | 9.73e-10 |
| Potential energy | 1.78e-15 | 1.74e-10 |
| Kinetic energy | 1.05e-17 | 6.72e-14 |
| Pressure component | 8.68e-18 | 8.51e-13 |
| Cell vector | 0 | 0 |

For small shapes source uses a first-order approximation, with its
consistent derivative. Native uses the exact normalized well. Independent
same-coordinate corrections reduce energy differences below `2.23e-16`
and force differences below `8.12e-17`. Raw results are retained as well.

Twenty independent manual energy/endpoint-work checks agree within
`3.56e-15`. NVE refinement ratios range from `3.99992` to `4.00004`.
All 24 source trajectories and 48 additional point/sphere/ellipsoid bath
controls continue exactly. Tests also check Cartesian/nine affine
derivatives, molecular image shifts, 80-digit exponential references,
poles, removable limits, tiny transverse displacements whose cosines
have rounded to one and deleted-file protocol continuation.

The proper-torsion benchmark was rerun after sharing angular kernels;
all 63 source controls and 102 continuations still pass.
[Feature equations, import and references](../../../docs/bending-extensions.md).
