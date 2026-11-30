# Screened and spline MEAM image validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MEAM/MANYBODY enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.meam_images --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/meam-image-results
```

[Results](results.json) retain 46 source controls, 322 source frames and
59 exact continuations. Each source folder includes `in.run`, complete
`system.data`, coefficients named `model.rebo`, optional `model.parameters`,
dumps and thermo JSON. The generic coefficient filename can contain a
conventional/MS library or spline potential. Dynamics folders also retain
native midpoint checkpoints. No source code is changed.

Eight material geometries cover Cu/Ni FCC, Cu-Ni, Ga, H-Ga, BCC Ti, Ti-O
and partly periodic wide-ellipse screening. Every material has static,
NVE, NVT and four-repeat supercell controls. Seven fully periodic cases
add NPT. Five Cu-Ni controls exercise alloy rules, dynamic/reference
backgrounds and second neighbors. Two controls compare conventional/MS
NULL mappings. Source neighbor skin 2 covers the full geometric screening
radius, including translated screeners beyond the density cutoff.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.50e-15 |
| Velocity | 8.00e-15 |
| Owner force | 7.33e-14 |
| Energy per primary cell | 8.98e-14 |
| Kinetic energy per primary cell | 5.70e-19 |
| Native pressure component | 1.07e-14 |
| Cell vector | 1.73e-15 |

All 23 source trajectories continue exactly. Thirty-six additional native
controls cover each family under NVE/NVT/NPT and Langevin baths, for point,
sphere and oriented-body states with nonzero rotations.

Cu/Ni/Ga fitted cohesive energies agree within `1.42e-10`. The independent
26-neighbor angular-density identity gives `(-26/2)^2=169` within
`5.69e-14`. Integrated work moving a translated screener outside the
density cutoff agrees within `2.48e-15`. NVE refinement ratios across the
three families range from `3.9999558` to `4.0000851`.

The `titanium-oxygen-null-primitive-static` folder is an intentional source
rejection diagnostic, separate from the 46 successful comparisons. The
pinned spline reader requires one atom type per file element and rejects
an additional NULL type. Its unchanged input, data and error text remain
recorded. Native evaluation matches the active two-type cell exactly and
gives the ignored particle zero force. Unit tests cover the same extension.

Native tests check Cartesian/nine affine derivatives, full supercell owner
projection, winding, permutations, domains/limits and continuation after
deleting library, parameter and spline files. Eleven archived MEAM
checkpoint cases also retain bitwise-identical completed snapshots.

Metal-unit conversion uses `1.0364269e-4` native mass per amu,
`8.617343e-5` eV/K and `1.6021765e6` bar per native pressure unit.
Input fit SHA-256 values are in the results JSON.

[Screening graph, density counting and conventions](../../../docs/meam-images.md).
