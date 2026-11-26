# Native multi-state MEAM validation

Reproduce with NumPy and a LAMMPS executable containing MEAM:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.msmeam_materials --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/msmeam-materials
python3 -m unittest tests.test_meam_multistate -v
```

The recorded reference is LAMMPS 22 Jul 2025 Update 4. The native model
uses the real `library.msmeam` and `HGa.msmeam` coefficient files, whose
SHA-256 hashes are recorded in [results.json](results.json). The engine
runs independently of LAMMPS.

The 26 matched cases cover 16 hydrogen atoms in eight molecules, distorted
108-atom gallium and H-Ga crystals, a triclinic H-Ga cell, H-Ga NVT,
gallium NPT, all 15 reference structures and nondefault angles, L12
second-neighbor, background and embedding conventions on a four-atom alloy
cluster. All six trajectories restart exactly from native checkpoints.
Maximum absolute differences in these matched cases were:

| Observable | Maximum difference |
| --- | ---: |
| Pair plus embedding energy | 9.67e-13 eV |
| Cartesian force | 9.10e-13 eV/Angstrom |
| Pressure tensor | 1.78e-15 eV/Angstrom^3 |
| Analytic force versus central energy derivative | 2.41e-7 eV/Angstrom |

Independent analytic limits give -4.469999991935682 eV for the H2 reference
dimer versus -4.47 eV, and -2.896999999968238 eV/atom for perfect FCC Ga
versus -2.897 eV/atom. Residuals reflect pair-table interpolation.

A separate diagnostic deliberately enables legacy `mixture_ref_t=1` and
sets hydrogen's `ibar` to 1 in a temporary library. Native and LAMMPS
energies agree within 1.78e-15 eV. For one coordinate, the negative central
derivative of LAMMPS energies is 1.3815828362240266 eV/Angstrom. The native
force is 1.3815828127718766, while the LAMMPS force is 7.973774479105614.
The reference MS force path omits derivatives of the raw primary
weight-density sums used by its mixed reference normalization. The native
force includes those derivatives. This intentional conservative-force
difference is recorded separately, rather than included in the matched-case
error maxima. A permanent unit test checks this energy-gradient behavior.
The supplied H-Ga parameter file uses the standard `mixture_ref_t=0`.

Other unit checks include the analytic hydrogen energy at an exact table
knot, reduction to conventional MEAM with squared primary weights when
secondary channels vanish, all Cartesian and six strain derivatives,
secondary-channel effects, null mappings, invalid file formats and flags,
minimization and checkpoint continuation after deleting both source files.
These establish implementation agreement for the recorded configurations;
they do not validate material parameters or long-time phase behavior.

Units and full 3N translational temperature follow the
[conventional MEAM benchmark](../meam-materials/README.md). `ialloy=1` is
required for MS-MEAM. [Equations, reference conventions and supported scope](../../../docs/ms-meam.md).
