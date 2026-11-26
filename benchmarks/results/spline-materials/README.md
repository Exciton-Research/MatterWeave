# Native spline-MEAM materials

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw results and potential-file SHA-256 hashes](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.spline_materials --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out spline-results
python3 -m unittest tests.test_meam_spline -v
```

Perturbed 128-atom BCC configurations exercise the original titanium file
and the multicomponent Ti-O file with one dilute oxygen substitution.
Trajectory cases contain 13 frames at 0.0001 ps; a triclinic case checks
the full static force/virial calculation. These configurations validate
the equations and file handling, not a phase-stability or parameter-fit claim.

| Case | Largest force difference, eV/Angstrom | Largest energy difference, eV | Exact midpoint restart |
| --- | ---: | ---: | --- |
| Ti | 3.54e-15 | 2.73e-12 | Yes |
| Dilute Ti-O | 1.77e-13 | 3.64e-12 | Yes |
| Triclinic Ti-O | 1.40e-13 | 1.03e-12 | -- |

All positions in the Ti trajectory match exactly; Ti-O positions differ
by at most 4.45e-16 Angstrom. Triclinic coordinate conversion differs by
at most 8.89e-15 Angstrom. The six pressure components and translational
kinetic energy are checked in matched metal units. Native mass/pressure
conversion uses exact reference constants; no energy offset is fitted.

Real-table finite differences give maximum force errors of 1.20e-7,
5.73e-8 and 2.20e-7 eV/Angstrom, including differentiation of a 128-atom
total energy. Separate tests verify a closed-form three-body angular
force, all five mixed-species function derivatives and six cell derivatives.

Native trajectory evaluation takes approximately 10.1 seconds per
12-timestep orthorhombic case on this machine. These are Python reference
kernel measurements, not a claim of LAMMPS-equivalent throughput.
[Equations, file formats and supported scope](../../../docs/spline-meam.md)
