# Native adaptive reactive hydrocarbon validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.airebo_materials --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/airebo-materials
python3 -m unittest tests.test_airebo -v
```

The reference was built from LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, reports 13 Nov 2026, and uses
serial MANYBODY/MOLECULE. The engine is native Python and has no LAMMPS
runtime dependency. [results.json](results.json) records file hashes,
per-case differences, analytic energies and observed timings.

The 87 comparisons cover real `CH.airebo`, `CH.airebo-m` and `CH.airebo-bc`
files. Each model is checked under every intermolecular/torsion flag
combination on isolated pairs, cutoff switching, active explicit torsion,
partial bond-order switching, fractional coordination and connection paths
of up to three bonds. Additional cases check a nondefault cutoff, coherent
periodic path images, a distorted 360-atom two-layer carbon sheet, C/H NVT
and a 64-atom carbon nanoparticle under triclinic NPT. All nine trajectory
cases restart exactly from native checkpoints.

| Observable | Maximum absolute difference |
| --- | ---: |
| Potential energy | 4.04e-10 eV |
| Cartesian force | 1.80e-10 eV/Angstrom |
| Pressure tensor | 2.77e-13 eV/Angstrom^3 |
| Cell vectors | 1.23e-10 Angstrom |
| Analytic force versus central energy difference | 8.50e-8 eV/Angstrom |

Independent carbon-pair energies at 4 Angstrom are
-0.0026720592821523896 eV for AIREBO/AIREBO-BC and
-0.002314113037904133 eV for AIREBO-M. Native and analytic formulas agree
to the recorded floating-point precision. Unit tests independently check
both radial force formulas, all Cartesian and six strain derivatives in
switching regions, connectivity products, bond-centric cross forces,
flag effects, smooth cutoff endpoints, periodic image consistency,
malformed files and controls, and continuation after deleting coefficient
files. Shared REBO checks also cover null mappings and minimization.

The 360-atom five-frame native trajectories took 4.60, 5.58 and 5.17 s
for AIREBO, AIREBO-M and AIREBO-BC on this environment. These are Python
reference-kernel observations, not an estimate of distributed performance.
The short trajectories validate implementation/integration, rather than
material stability or the physical accuracy of a parameter fit.

Both cutoff endpoint and start are specified explicitly to the reference,
including the nondefault-cutoff case. Metal-unit conversions and full 3N
temperature follow the [REBO benchmark](../rebo-materials/README.md).
Pressure control fixes the origin and disables cell flips.
[Equations, numerical conventions and scope](../../../docs/airebo.md).
