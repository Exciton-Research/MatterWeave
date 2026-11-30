# Adaptive hydrocarbon image validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MANYBODY enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.airebo_images --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/airebo-image-results
```

[Results](results.json) retain 108 source controls, 360 source frames and
57 exact continuations. Each source folder has portable `in.run`,
`system.data`, a complete coefficient file named `model.rebo`, dump and
thermo JSON. The coefficient name is generic; its contents/header select
the actual AIREBO, AIREBO-M or AIREBO-BC fit. Dynamics folders include
native midpoint checkpoints. Source code is unchanged.

Sixty controls span all three families, all four LJ/torsion flag pairs,
and graphene, bilayers, partial paths, inner bond-order switches and outer
self-image cells. Twelve additional static controls cover diamond, mixed
C/H chains, fractional chains and overlapping NULL mappings. Nine explicit
six-repeat source supercells validate image counts and projected forces.
Twenty-one source trajectories cover diamond NVE/NVT/triclinic NPT,
bilayer NVE/NVT and partial-path NVE/NVT. Six controls use the standard
3-sigma cutoff instead of the smaller 1.4-sigma controls.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Velocity | 1.34e-15 |
| Owner force | 4.34e-13 |
| Energy per primary cell | 3.27e-13 |
| Kinetic energy per primary cell | 1.36e-18 |
| Native pressure component | 1.01e-14 |
| Cell vector | 4.45e-16 |

Eighteen independent LJ/Morse self-image lattice sums, including their
six virial components and exact cutoff endpoints, agree within
`1.74e-18`. One-owner translation forces are exactly zero. NVE refinement
ratios across all three families range from `4.0000057` to `4.0000364`.

All 21 source trajectories continue exactly. Another 36 native controls
cover each family with point, sphere and oriented-body states under
NVE/NVT/NPT and Langevin baths, preserving nonzero rotational states.
Tests include real-mass triclinic midpoint pressure continuation and
deleted-potential protocols in both JSON forms. Image construction uses
identical scalar coordinate/cell arithmetic before and after reload.

Source metal-unit conversion uses `1.0364269e-4` native mass per amu,
`8.617343e-5` eV/K and `1.6021765e6` bar per native pressure unit.
Fit SHA-256 values are recorded in the results JSON. Explicit switching
starts/endpoints are supplied in both implementations.

[Image counting, screening and domains](../../../docs/airebo-images.md).
