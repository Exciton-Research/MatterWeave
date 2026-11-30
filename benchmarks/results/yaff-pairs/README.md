# YAFF switched-pair validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), YAFF, MOLECULE
and KSPACE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.yaff_pairs --lmp /path/to/lmp --out /tmp/yaff-results
```

[Results](results.json) retain 84 matched-input source controls, 444 source
frames, 78 exact native continuations and a separate image-cutoff audit.
Coordinate/coefficient data, input decks, dumps, raw thermo, analytic
source corrections and midpoint checkpoints are retained.

| Observable | Maximum absolute raw difference |
| --- | ---: |
| Position | 2.40e-14 |
| Velocity | 8.00e-12 |
| Force | 6.67e-9 |
| Potential energy | 9.00e-9 |
| Pressure tensor | .00937483 |

Source uses its polynomial erfc approximation and rounded force
coefficient `1.12837917`. Independent reconstruction of those arithmetic
choices leaves energy residual `1.08e-14` and force residual `2.31e-13`.
The raw pressure maximum comes from source Ewald omitting the nonneutral
background energy's volume derivative. After that separately predicted
convention is included, pressure residual is `1.12e-15`. All raw values
remain in each case record; no source energies, trajectories or code are
modified to force agreement.

Controls cover LJ/MM3, three mixing rules, zero/positive/oversized switch
widths, optional energy shifting, distances through both cutoff paths,
point and mixed Gaussian radii, ignored unlike gamma, molecular weights,
NVE/NVT/NPT and one-atom cells with complete images. Forty-eight additional
native point/sphere/body ensembles cover four baths, all with exact
continuation. NVE refinement checks include configurations in the cubic
switch interval.

There are 1512 independent radial controls using high precision
polynomials, exponentials and Gaussian series. Maximum scaled van der
Waals error is `2.65e-15`; maximum absolute charge-kernel error is
`2.23e-16`. Tests also check Cartesian forces, all nine cell changes,
nonneutral background work, imports and deleted-source continuation.

The separate length-1.7/cutoff-3.4 audit reproduces a strict cutoff tie:
one ghost-coordinate source image lies just inside the cutoff, while
the native lattice vector is exactly on it. Extra source real-space
energy `.000190700350499` and one diagonal pressure contribution
`.000294101600583` are reconstructed within `1.28e-17`. Matched primitive
controls use length 1.73 so their image distances avoid this discontinuity.

See [equations, coefficient conventions and source differences](../../../docs/yaff-pairs.md).
