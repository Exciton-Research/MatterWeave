# CHARMM CMAP validation

Reproduce from the MatterWeave repository with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cmap --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/cmap-results
```

[Results](results.json) retain 91 source controls, 951 source frames and
67 exact checkpoint continuations. Every source directory contains a
relative `in.run`, `system.data`, the unchanged `coeff.cmap`, atom dump
and thermodynamic JSON. Each directory can run independently after
copying it. The source runs use `real` units. Native energy, coordinates
and masses retain their numeric values; time/velocity, bath and pressure
parameters use the conversions in the [feature docs](../../../docs/cmap.md).

All six CMAP types in both CHARMM22 and CHARMM36 files are checked with
NVE, NVT and NPT, plus map corners and periodic seams. Further controls
cover an independent synthetic map, a reversed chain, multiple overlapping
corrections, periodic images of the backbone and a disabled term.

| Observable | Maximum absolute source/native difference |
| --- | ---: |
| Position | 1.25e-14 |
| Velocity | 8.19e-16 |
| Force | 1.67e-13 |
| Potential energy | 5.64e-14 |
| Kinetic energy | 1.05e-16 |
| Pressure component | 3.30e-17 |
| Cell vector | 0 |

The independent analytic surface
`0.3 + cos(phi) + 0.3*sin(psi) + 0.2*sin(phi)*cos(psi)` checks 576 grid
nodes and 576 interior samples. Maximum node-energy error is `7.22e-16`.
Relative to the continuous analytic function, the finite-grid spline has
maximum sampled energy error `1.43e-5` and nodal derivative error `2.68e-5`.
Those interpolation errors differ from source/native disagreement.

Halving the timestep from `.004` to `.001` gives energy-error ratios
`4.00005/4.00001` for the synthetic surface and `4.00119/4.00030` for
CHARMM36. Forty-three matched source dynamics controls and twenty-four
additional native point/sphere/ellipsoid ensemble controls save and
continue every position, velocity, force, spin, bath variable, energy,
pressure and cell value exactly.

Unchanged coefficient SHA-256 hashes:

```text
charmm22.cmap 6b9a8227b4186db51fbb04686f0c2bb9005b0405ea7372cbffab34653b326dfd
charmm36.cmap 23009ad42b879906619996bb17146dac2242a2072960e5b82c2d6a36b49097e9
```

The validation tests implementation behavior for these inputs; it does
not establish protein conformational accuracy for an arbitrary system.
