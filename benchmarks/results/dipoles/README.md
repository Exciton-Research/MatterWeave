# Dipolar rigid-particle validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dipoles --lmp /path/to/lmp --out dipole-results
python3 -m unittest tests.test_dipoles -v
```

Ten trajectories cover 560 snapshots of unequal-mass, two-type,
27-particle dipolar systems in tilted cells. Cases include charged and
pure dipoles, dielectric scaling, omission of the charge-charge term,
uniform and selected fields, NVT chains/substeps and isotropic NPT.
Native moments follow quaternions; reference particles use
`atom_style hybrid sphere dipole` and `update dipole/dlm`. An additional
same-state triaxial comparison tests forces, torques and energy without
assuming spherical kinetic moments.

| Case | Largest dipole-component difference | Largest position difference |
| --- | ---: | ---: |
| Charged dipoles, dt=0.002 | 5.62e-9 | 2.46e-13 |
| Charged dipoles, dt=0.001 | 1.41e-9 | 5.87e-14 |
| Pure dipoles | 5.63e-9 | 2.63e-13 |
| Dielectric 2.3 | 5.62e-9 | 1.10e-13 |
| Charge-charge term omitted | 5.62e-9 | 2.48e-13 |
| Separate native Coulomb solver | 5.62e-9 | 2.46e-13 |
| Uniform field | 5.65e-9 | 2.47e-13 |
| Selected field | 5.62e-9 | 2.46e-13 |
| NVT, three-link chain/substeps | 6.25e-9 | 2.63e-13 |
| Isotropic NPT | 6.25e-9 | 1.78e-7 |

Native principal-axis quaternion splitting and reference dipole-based
DLM integration use different body frames. Their observable moment
difference decreases by about four when dt halves. Native NVE energy
error per particle decreases from 2.14530e-11 to 5.36327e-12. NPT also has
the existing finite-step pressure-splitting difference; the largest cell
difference is 3.04e-7. Every trajectory passes exact midpoint continuation
for positions, velocities, orientations, angular momentum, actual forces,
torques and thermostat energy/state.

For forces evaluated on identical reference states, largest differences
are 1.38e-16 for force, 1.49e-16 for torque and 1.71e-16 for energy.
The triaxial static comparison gives energy/force/torque differences
6.94e-17, 3.82e-17 and 2.09e-17. Aligned side/end pair energies and forces,
and an orthogonal uniform-field torque, match their closed forms exactly
in the measured calculation. The charge-charge omission case subtracts a
LAMMPS `coul/cut` interaction through `hybrid/scaled`, retaining both
mixed charge-dipole terms and dipole-dipole terms.
The separate-solver case combines native dipoles with `Coulomb`, matching
the full reference interaction without counting charge-charge energy twice.

## Electric-field pressure convention

The reference pair tally uses `x_a*F_b`, while `fix efield` tallies shear
as `F_a*x_b`. Its KOKKOS field implementation has the same transpose.
Native evaluation consistently exposes the former convention and
additionally retains lower moments for coordinate work. The benchmark
stores both the raw pressure difference and the error after converting
the field contribution into a consistently ordered tensor. Raw maximum
differences reach 1.90972e-5 for the selected field; they are not hidden.
After this explicit reporting conversion, the largest pressure difference
is 4.57e-11 across all cases. A separate pressure gate requires at most
2e-9. Diagonal pressure and isotropic cell motion are unaffected by the
transpose conversion.

Reference temperature uses all `6*N` body degrees of freedom. Pressure
uses center translation. The NPT reference control explicitly disables
MTK because its default rotational correction differs from native
center-pressure dynamics. Independent native checks retain default MTK
and verify second-order extended-energy convergence in all four modes.

## Independent execution checks

Unit tests differentiate every Cartesian force and orientation torque,
as well as all nine cell-work components. They also cover angular-momentum
balance, global rotation covariance, the charge-only and mixed limits,
special Coulomb weights, a separate charge solver, periodic images and
cutoff boundaries, time reversal, NVE/NVT/NPT energy convergence and
invalid coefficients. Charge-equilibration composition is explicitly
rejected because its charge minimum lacks the new terms.

Exact continuation checks cover NVE, NVT, rotational Langevin and all four
native NPT modes, including an external charged-particle field with its
position virial. CLI thermodynamics, body temperatures, protocol stages
and safe parameter serialization are exercised. The example composes
Gay-Berne, dipolar interactions and a uniform field for 201 snapshots.
The source and installed-wheel suites pass 315 tests. The minimal
standard-library suite passes with 154 optional-dependency skips.
Sixty-three older version 17-24 archives retain bitwise identical
continuation across 252 snapshots, including energy and ensemble state;
eleven older version 1-11 fixtures also retain exact continuation.

[Equations, example, references and remaining scope](../../../docs/dipoles.md)
