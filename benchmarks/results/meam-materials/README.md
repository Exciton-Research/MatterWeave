# Native conventional MEAM validation

Reproduce from the MatterWeave repository with NumPy and a LAMMPS build
containing the MEAM package:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.meam_materials --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/meam-materials
python3 -m unittest tests.test_meam -v
```

The recorded reference is LAMMPS 22 Jul 2025 Update 4. The benchmark uses
`library.meam`, `Cu.meam`, `Ni.meam`, `SiC.meam`, `AlSiMgCuFe.meam`,
`library_2nn.meam` and `MoCoNiVFeAlCr_2nn.meam`; their SHA-256 hashes are in
[results.json](results.json). Parameters are evaluated by native Python
MEAM; no LAMMPS library or executable is used by the engine.

The 36 matched cases include:

- Distorted 108-atom Cu and Ni, 216-atom SiC, a 108-atom five-element
  second-neighbor alloy and a triclinic 128-atom seven-element alloy.
- Ni triclinic dynamics, Cu NVT and Cu NPT in isotropic, independent-axis,
  triclinic and nonhydrostatic stress modes.
- All 15 pair reference structures, three alloy mixing modes, optional
  density-normalization conventions, all Rose forms, nondefault reference
  angles and L12 second-neighbor corrections on a partially screened alloy
  cluster.

Across the recorded cases, maximum absolute differences were:

| Observable | Maximum difference |
| --- | ---: |
| Pair plus embedding energy | 4.21e-12 eV |
| Cartesian force | 1.11e-11 eV/Angstrom |
| Pressure tensor | 7.10e-14 eV/Angstrom^3 |
| Cell vectors | 1.74e-12 Angstrom |
| Analytic force versus central energy derivative | 3.05e-7 eV/Angstrom |

The independent perfect FCC Cu calculation gives
-3.540000000058513 eV/atom versus the analytic -3.54 eV/atom. The difference
comes from the specified pair-table interpolation. All eleven trajectory
cases continue exactly from native checkpoints. The short trajectories
check integration and serialization; they do not establish phase stability
or validate the physical accuracy of a potential file. Timings in the JSON
are observations for this Python reference kernel and these system sizes.

Unit tests additionally check an independent dimer energy, Cartesian and
six strain derivatives, negative angular-density branches, composition
normalization for a noncubic element, a screening atom outside the force
cutoff, null element mappings, invalid files, native minimization, scalar
versus array dynamics and restart after deleting both source potential
files. The engine's scalar MEAM implementation requires no NumPy.

The metal-unit comparison uses 1.0364269e-4 eV ps^2/Angstrom^2 per amu,
1.6021765e6 bar per eV/Angstrom^3 and 8.617343e-5 eV/K, matching the
reference executable. Temperature includes all 3N translational degrees
of freedom. Pressure control uses fixed point (0,0,0) and disables cell
flips. [Equations, file syntax and supported scope](../../../docs/meam.md).
