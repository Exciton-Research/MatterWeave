# Bend-weighted torsion validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE and
EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bend_weighted_dihedrals --lmp /path/to/lmp --out /tmp/bend-weighted-results
```

[Results](results.json) retain 64 matched source controls, 280 source
frames and 66 exact native continuations. Tables, data, decks, dumps, raw
thermo and midpoint checkpoints are retained. Four additional source
decks audit independent-energy coupling in every table mode.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Force | 7.49e-15 |
| Potential energy | 1.95e-15 |
| Pressure tensor | 5.65e-18 |

Matched source cases use `NOF` spline input and apply no energy, force or
pressure correction. They cover positive/negative envelope scale, shifted
onsets, runtime counts 5/11, NVE/NVT/NPT, angle scans, roots and quadratic
continuation beyond the roots, reversed topology and winding. The source
quadratic is not clipped above its root; native follows that behavior.

Forty-eight additional native point/sphere/body ensembles cover
linear/spline and supplied-force/`NOF` modes, including Langevin. All four
modes have NVE drift ratios approaching four. Eighty-four independent
energy/angular-work checks verify torsional and both bending derivatives;
maximum error is `8.89e-16`.

In the three nonconservative source table modes, raw energy and torsional
force are independently interpolated. Native integrates the force and
uses that conservative energy for both bending derivatives. The audits
verify both conventions independently, with errors below `8.4e-17`.
For linear `NOF`, source energy `.04764961213` versus native
`.03298443844` gives second-bend work `.13614174896` versus `.09424125268`.
`NOF` spline agrees directly. The maximum observed Cartesian force
difference in the other audited modes is `.03685873`; it is not hidden in
the matched-control statistics. See
[equations and source conventions](../../../docs/bend-weighted-dihedrals.md).
