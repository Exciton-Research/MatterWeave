# Native QTPIE and relative-potential charge validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.overlap_charges --lmp /path/to/unmodified/lmp \
  --matched-lmp /path/to/constant-aligned/lmp --lammps /path/to/lammps \
  --out /tmp/overlap-charges
python3 -m unittest tests.test_overlap_qeq -v
```

Both reference executables are serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with REAXFF/MOLECULE.
The [ACKS2 report](../acks2-materials/README.md) provides the exact
isolated-build commands and one-constant patch used for the second
executable. No force or pair-energy code is patched. MatterWeave does
not require either executable at runtime.

[results.json](results.json) records four standalone comparisons and
thirteen reactive cases. Standalone QTPIE and relative-potential QEq
charges match the **unmodified** source, with and without a uniform field.
An independent dense augmented solve validates effective electronegativities
and charges on mixed four-site clusters. Five stretched-water geometries,
NVE/NVT/triclinic NPT water dimers for both methods, and two imported
96-atom trajectories validate ReaxFF integration. The imported cases use
exactly the first 32 complete O,H,H molecules in the supplied periodic
cell. All eight reactive trajectories restart exactly.

| Check | Maximum absolute error |
| --- | ---: |
| Standalone charge versus unmodified source | 2.36e-16 elementary charge |
| Standalone charge versus independent dense solve | 8.33e-17 elementary charge |
| Effective chi versus independent dense formula | 2.23e-16 eV |
| Standalone force versus energy derivative | 1.31e-11 eV/Angstrom |
| Reactive charge versus constant-aligned source | 1.66e-13 elementary charge |
| Reference base reactive energy at its charges | 1.37e-11 kcal/mol |
| Reference base reactive force at its charges | 6.13e-12 kcal/mol/Angstrom |
| Reference base configurational pressure | 4.52e-16 kcal/mol/Angstrom^3 |
| Native full reactive force versus energy derivative | 9.89e-8 kcal/mol/Angstrom |

The native model reports the energy using **effective** electronegativity,
including its full geometry derivatives. The source charge fixes compute
the same effective electronegativity for the charge equations, but the
reference ReaxFF pair model retains absolute chi in its self energy and
its usual fixed-charge force; `fix efield` adds ordinary `q*E` forces.
Consequently, the native full energy/force is deliberately different.
Raw differences reach 304.04 kcal/mol and 17.68 kcal/mol/Angstrom on the
96-atom QTPIE case. They are recorded explicitly. The report does not
claim matching LAMMPS trajectories or a drop-in pair/fix replacement.

Reference checks therefore compare base reactive energy/forces at the
reference charges, removing its external `q*E` using real-unit conversion
`23.060549`. The separately recorded correction decomposition checks that
the native complete result includes the effective-chi energy and force.
Force-energy derivatives, analytic dimer solutions, and independent dense
charge formulas validate the conservative model. The reactive charge
solver uses `332.06371/23.02` to minimize the reported pair energy; the
common reference charge-solver constant is aligned by the published patch.
Standalone checks retain unmodified `14.4`. Neither convention is hidden
in a reference error tolerance.

The 96-atom three-frame trajectories take 0.17-0.19 s with Python 3.14.4
and NumPy 2.5.5 in this environment. These are short single-process
reference-kernel checks, not material-stability or force-field-accuracy
claims. Input file hashes and per-case timings are published.

Unit tests additionally check analytic dimer forces and neutral QTPIE
dissociation, every Cartesian and nine cell-work derivatives, periodic
image/translation invariance, nonzero total charge, homonuclear neutral
systems, zero-field equivalence of relative QEq and ordinary shielded QEq,
energy-error convergence under timestep refinement, unstable stationary
points and convergence failures. Standalone and reactive models restart
exactly in NVE, NVT and all four native pressure modes. Protocols continue
after deleting charge parameters, Gaussian exponents and reactive force
fields. [Equations, units and supported scope](../../../docs/overlap-charges.md).

All 399 source and installed-wheel tests pass. The minimal-dependency
suite passes with 177 array-dependent skips. All fourteen archived
QEq/ReaxFF and four ACKS2 checkpoints retain identical continuations;
the 63 pressure archives retain identical results, and eleven older
checkpoint formats continue exactly. Parent source checks pass; the
parent documentation check cannot complete without Doxygen.
