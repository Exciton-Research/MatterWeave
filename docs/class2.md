# Native Class II molecular force fields

The engine implements the base LAMMPS `class2` bond, angle, dihedral and
improper styles, including every bonded cross-term family, plus the
`lj/class2` 9-6 pair potential. These are the mathematical terms used by
Class II force fields such as COMPASS and PCFF. Force-field assignment
and parameter libraries are separate inputs; coordinates alone do not
determine a force field.

All forces and six virial components are analytic. The terms work with
serial and NumPy dynamics, minimization, temperature/pressure control,
staged protocols and self-contained checkpoint restart. Native execution
does not call LAMMPS.

## Run an imported molecular system

The [32-atom example](../examples/class2-molecules.json) imports topology,
charges, both molecular types, and all coefficients from its companion
[LAMMPS data file](../examples/class2-molecules.data). It includes all
bonded cross terms, 9-6 LJ and cut Coulomb interactions.

```sh
matterweave --input examples/class2-molecules.json --backend numpy \
  --pressure --dump class2.dump --checkpoint class2.npz > class2.csv
matterweave --resume class2.npz --backend numpy --steps 100 \
  --pressure > continued.csv
```

For an existing system, select each source style explicitly:

```json
{
  "version": 1,
  "system": {"file": "my-system.data"},
  "potentials": [
    {"style":"class2_bonds", "topology":"system", "lammps_coefficients":"class2"},
    {"style":"class2_angles", "topology":"system", "lammps_coefficients":"class2"},
    {"style":"class2_dihedrals", "topology":"system", "lammps_coefficients":"class2"},
    {"style":"class2_impropers", "topology":"system", "lammps_coefficients":"class2"},
    {"style":"class2_lj", "lammps_coefficients":"lj/class2", "cutoff":10.0},
    {"style":"coulomb", "cutoff":10.0}
  ],
  "special_bonds":{"bonds":"system", "lj":[0,0,1], "coul":[0,0,1]},
  "dt":0.001,
  "steps":1000
}
```

Use the exclusion weights, cutoffs, masses, time units and timestep of
your actual parameter set. Input values retain their source units;
there is no automatic conversion from LAMMPS `real` or `metal` units.
The example uses consistent reduced units and illustrative coefficients.
Long-range electrostatics use the existing `ewald` or `pppm` terms in
place of `coulomb`; the 9-6 term remains separate.

## Classes and coefficient order

Every topology row contains particle IDs followed by its interaction type.
Run files use zero-based particle rows; the serial API supports arbitrary
integer IDs. Coefficient rows begin with the corresponding type. Angles
and phases in the native API/JSON are **radians**. Data-file import
converts LAMMPS degrees, including phases and all cross-term angles.

Class II coefficients retain the LAMMPS energy factors: no factor of
one-half and no stiffness doubling. This differs from the existing
native harmonic and Urey-Bradley classes.

| Class / native style | Main coefficient row after type | Optional cross-term fields |
| --- | --- | --- |
| `Class2Bonds` / `class2_bonds` | `r0,K2,K3,K4` | None |
| `Class2Angles` / `class2_angles` | `theta0,K2,K3,K4` | `bond_bond`, `bond_angle` |
| `Class2Dihedrals` / `class2_dihedrals` | `K1,phi1,K2,phi2,K3,phi3` | `middle_bond_torsion`, `end_bond_torsion`, `angle_torsion`, `angle_angle_torsion`, `bond_bond13` |
| `Class2Impropers` / `class2_impropers` | `K,chi0` | `angle_angle` |
| `Class2LennardJones` / `class2_lj` | Pair rows `i,j,epsilon,sigma,cutoff` | `special_bonds`, `mix`, `cutoff_mode`, `search`, `skin` |

Bonds and angle bending use `K2*d^2 + K3*d^3 + K4*d^4`. Proper torsions
use `sum_n K_n*(1-cos(n*phi-phi_n))`, with n=1,2,3. Improper energy is
`K*(mean_signed_out_of_plane_angle-chi0)^2`. It averages the three signed
out-of-plane angles around the **second atom**, as in LAMMPS class2;
it is distinct from a harmonic angle between two bond planes.

| Cross field | Coefficients after type | LAMMPS section |
| --- | --- | --- |
| `bond_bond` | `M,r1,r2` | BondBond Coeffs |
| `bond_angle` | `N1,N2,r1,r2` | BondAngle Coeffs |
| `middle_bond_torsion` | `A1,A2,A3,r2` | MiddleBondTorsion Coeffs |
| `end_bond_torsion` | `B1,B2,B3,C1,C2,C3,r1,r3` | EndBondTorsion Coeffs |
| `angle_torsion` | `D1,D2,D3,E1,E2,E3,theta1,theta2` | AngleTorsion Coeffs |
| `angle_angle_torsion` | `M,theta1,theta2` | AngleAngleTorsion Coeffs |
| `bond_bond13` | `N,r1,r3` | BondBond13 Coeffs |
| `angle_angle` | `M1,M2,M3,theta1,theta2,theta3` | AngleAngle Coeffs |

Cross terms retain the equations and coefficient order in the references
below. Missing native cross rows contribute zero, an intentional
convenience compared with LAMMPS requiring explicit coefficient setup.
Supplied cross rows require a known main type. Duplicate rows, missing
types, nonfinite coefficients, overlapping bonds and undefined angle
planes fail explicitly.

Endpoint order is preserved. Reversing an angle or torsion without also
swapping its asymmetric endpoint coefficients changes its force field.
The implementation never sorts endpoints before evaluating these terms.
Periodic geometry follows connected bond paths, with minimum-image bonds
and a local unwrapped molecular virial.

## The 9-6 pair term

`E=epsilon*[2*(sigma/r)^9-3*(sigma/r)^6]` has its minimum `-epsilon`
at `r=sigma`. The sigma convention differs from 12-6 LJ's zero crossing.
Like-pair coefficients are required for every particle type; explicit
unlike-pair rows override mixing.

Unspecified unlike epsilon and sigma always use sixth-power mixing.
`mix` selects **only the cutoff mixing**: geometric (default), arithmetic
or sixthpower. This matches LAMMPS class2, where the ordinary epsilon/
sigma mixing selection is ignored. `cutoff_mode` accepts `none` (default),
`energy_shift` or native conservative `force_shift`. The latter is an
extension beyond the base LAMMPS class2 pair style. `skin` enables a
reusable neighbor list; exact cell geometry is respected after changes.

LJ and Coulomb special weights remain independent. Pair Coeffs and
PairIJ Coeffs import supports epsilon, sigma and optional LJ cutoff.
The separate Coulomb term currently uses one global Coulomb cutoff;
per-pair Coulomb cutoffs, dispersion tail corrections and rRESPA are not
implemented by these classes. The newer `class2xe`/`class2/p6` bonded
styles are available through the [Class II extensions](class2-extended.md).

## Validation and references

The [benchmark](../benchmarks/class2_molecules.py) covers every bonded
family, all cross terms together, three cutoff mixing rules, explicit
cross coefficients, LJ energy shifting, independent exclusions, cut and
Ewald electrostatics, complete source-file import and exact restart.
[Measurements and reproduction](../benchmarks/results/class2-molecules/README.md)

Independent checks verify a quartic bond's hand-calculated energy and
force, the 9-6 minimum, and a planar threefold improper's restoring forces.
Tests differentiate energies against every Cartesian coordinate and all
six cell strains, isolate each cross family, and check energy convergence,
arbitrary IDs, asymmetric endpoint order, import errors, CLI continuation
and exact triclinic NPT restart.

References consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`:

| Manual | Implementation |
| --- | --- |
| [Bond class2](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_class2.rst) | `src/CLASS2/bond_class2.cpp` |
| [Angle class2](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_class2.rst) | `src/CLASS2/angle_class2.cpp` |
| [Dihedral class2](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_class2.rst) | `src/CLASS2/dihedral_class2.cpp` |
| [Improper class2](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_class2.rst) | `src/CLASS2/improper_class2.cpp` |
| [Pair class2](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_class2.rst) | `src/CLASS2/pair_lj_class2.cpp`, `pair_lj_class2_coul_cut.cpp`, `pair_lj_class2_coul_long.cpp` |
