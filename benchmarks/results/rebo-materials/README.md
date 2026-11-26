# Native second-generation REBO validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.rebo_materials --lmp /path/to/lmp \
  --potential /path/to/lammps/potentials/CH.rebo --out /tmp/rebo-materials
python3 -m unittest tests.test_rebo -v
```

The 13 comparisons use LAMMPS 22 Jul 2025 Update 4 and the actual `CH.rebo`
file. [results.json](results.json) records its SHA-256 hash, environment,
per-case errors and observed reference-kernel timings. The native engine
runs independently of LAMMPS.

Cases cover C2, H2, methane, ethylene and benzene; active nonplanar dihedral
bond order; fractional coordination; the carbon angular coordination switch;
a C-C bond crossing the force cutoff; 36-atom graphene with two periodic
directions; 216-atom triclinic diamond; methane NVT; and diamond triclinic
NPT. All eleven trajectory cases restart exactly from native checkpoints.
The short runs establish force/integration and serialization agreement;
they do not establish material stability or chemical accuracy.

| Observable | Maximum absolute difference |
| --- | ---: |
| Potential energy | 2.10e-11 eV |
| Cartesian force | 1.55e-12 eV/Angstrom |
| Pressure tensor | 3.98e-13 eV/Angstrom^3 |
| Analytic force versus central energy difference | 8.50e-7 eV/Angstrom |

An independent isolated-C2 radial calculation agrees with the native energy
-5.8684884102720964 eV to floating-point precision. Unit tests independently
check radial energies/forces for all three element pairs in both the inner
and transition intervals, full Cartesian and six strain derivatives,
bond-breaking continuity, image shifts, rotations, permutations, null types,
a polynomial spline oracle, malformed files, minimization and restart.

The benchmark uses native masses converted from amu by 1.0364269e-4,
pressure converted from bar by 1.6021765e6, full 3N translational temperature,
and temperature conversion 8.617343e-5 eV/K. The pressure controller fixes
the origin and disables cell flips. [Equations and scope](../../../docs/rebo.md).
