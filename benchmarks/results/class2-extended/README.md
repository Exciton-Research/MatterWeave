# Class II sixth-order and dissociation-aware terms

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with CLASS2,
MOLECULE and MOFFF packages:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.class2_extended --lmp /path/to/lmp \
  --out /tmp/class2-extended-results
```

[Results](results.json) retain 51 source controls, 867 source frames and
87 exact checkpoint continuations. Each source directory has a relative
`in.run`, complete molecular data and coefficients, an atom dump,
thermodynamic JSON and a continued native checkpoint. Copied directories
can run independently.

The controls isolate the main and every cross term of `class2/p6`
angles and `class2xe` angles/dihedrals, then combine the terms under
NVE/NVT/NPT. Additional geometries stretch an endpoint by factors
`1.001`, `2` and `4` in a larger cell. Observed maxima are:

| Observable | Maximum source/native absolute difference |
| --- | ---: |
| Position | 3.11e-15 |
| Velocity | 2.92e-16 |
| Force | 1.09e-14 |
| Potential energy | 2.06e-15 |
| Kinetic energy | 1.43e-16 |
| Pressure component | 1.57e-17 |
| Cell vector | 0 |

Independent angle references cover 36 combinations of bond lengths and
angles, with maximum energy/endpoint-force error `9.44e-16`. Twenty-four
perpendicular-angle torsion geometries have all six energy components
active; closed energy and radial/rotational endpoint work agree within
`3.34e-16`. These references use the manual equations independently of
the native geometry/force implementation.

Halving the timestep from `.004` to `.001` gives energy-error ratios:

| Model | First halving | Second halving |
| --- | ---: | ---: |
| Sixth-order angle | 4.000038 | 4.000009 |
| Dissociation-aware angle | 4.000040 | 4.000010 |
| Dissociation-aware dihedral | 4.000088 | 4.000023 |

All 51 matched dynamics trajectories continue exactly from their midpoint.
Thirty-six additional point/sphere/ellipsoid controls cover NVE, NVT,
NPT and Langevin for each model. Continued positions, velocities,
forces, spin, energy, bath state, pressure and cell retain exact values.

The [feature documentation](../../../docs/class2-extended.md) records
coefficient order, units, small-extension evaluation, fixed topology,
angle geometry conventions and source references. These synthetic
controls validate the implementation, not a material parameter fit.
