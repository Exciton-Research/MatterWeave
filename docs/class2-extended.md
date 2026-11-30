# Sixth-order and dissociation-aware Class II terms

`Class2P6Angles`, `Class2XEAngles` and `Class2XEDihedrals` add the
LAMMPS `class2/p6` angle and `class2xe` angle/dihedral force laws.
They retain typed topology, asymmetric endpoint ordering, full analytic
forces, cell work, molecular data import and embedded continuation.
The [complete synthetic example](../examples/class2-extended.json) uses
sixth-order bending on one angle, dissociation-aware bending on another,
and a dissociation-aware torsion on the four-particle chain.

| Class | JSON style | Source style |
| --- | --- | --- |
| `Class2P6Angles` | `class2_p6_angles` | `angle_style class2/p6` |
| `Class2XEAngles` | `class2xe_angles` | `angle_style class2xe` |
| `Class2XEDihedrals` | `class2xe_dihedrals` | `dihedral_style class2xe` |

## Sixth-order bending

`Class2P6Angles` accepts typed `angles` rows `[i,j,k,type]` and main
`coefficients` rows `[type,theta0,K2,K3,K4,K5,K6]`. Its bending energy is
`sum(Kn*(theta-theta0)**n, n=2..6)`. The `bond_bond` and `bond_angle`
fields retain ordinary [Class II cross coefficients](class2.md).
Native equilibrium angles are in radians; molecular data import converts
source degrees without changing the bending coefficients.

## Dissociation-aware cross terms

The exponential extension `u(r)=1-exp(-alpha*(r-r0))` replaces linear
bond extension in the affected Class II cross terms. Its radial
derivative is `alpha*exp(-alpha*(r-r0))`. Native evaluation uses `expm1`
to retain small extensions accurately near equilibrium. As a stretched
bond grows, `u` approaches one and its radial derivative approaches zero.
The main angle/torsion and angle-dependent cross terms retain their
ordinary Class II equations.

`Class2XEAngles` accepts `coefficients=[type,theta0,K2,K3,K4]`. Its
additional terms are

```text
Ebb = D*u1(rij)*u2(rjk)          (one common alpha)
Eba = [D1*u1(rij) + D2*u2(rjk)]*(theta-theta0)
```

| Field | Values after the type |
| --- | --- |
| `bond_bond` | `D,alpha,r1,r2` |
| `bond_angle` | `D1,D2,alpha1,alpha2,r1,r2` |

`Class2XEDihedrals` accepts typed `dihedrals=[i,j,k,l,type]` and ordinary
main coefficients `[type,K1,phase1,K2,phase2,K3,phase3]`, in radians.
Its modified cross terms are

```text
Embt  = u2(rjk)*sum(An*cos(n*phi), n=1..3)
Eebt  = u1(rij)*sum(Bn*cos(n*phi), n=1..3)
       +u3(rkl)*sum(Cn*cos(n*phi), n=1..3)
Ebb13 = D*u1(rij)*u3(rkl)       (one common alpha)
```

| Field | Values after the type |
| --- | --- |
| `middle_bond_torsion` | `alpha2,A1,A2,A3,r2` |
| `end_bond_torsion` | `alpha1,alpha3,B1,B2,B3,C1,C2,C3,r1,r3` |
| `bond_bond13` | `D,alpha,r1,r3` |
| `angle_torsion` | `D1,D2,D3,E1,E2,E3,theta1,theta2` (unchanged) |
| `angle_angle_torsion` | `M,theta1,theta2` (unchanged) |

Every row begins with its type. Coupling amplitudes may have either sign;
all coefficients must be finite. Equilibrium lengths must be positive,
angles lie strictly between zero and pi, and inverse lengths `alpha`
must be nonnegative. A zero inverse length disables that exponential
extension. Native main phases and equilibrium angles use radians.
No implicit energy or length conversion is applied.

Endpoint order matters for the asymmetric coefficients. Missing cross
rows contribute zero, following existing native Class II behavior.
Periodic molecular geometry follows connected minimum-image bond paths;
the coherent local chain supplies the complete virial. All Cartesian
and nine affine derivatives differentiate the stated energy.
Native evaluation uses exact noncollinear angle geometry. The source
clamps the angle sine to `.001` near a straight angle; native evaluation
raises for an exactly undefined angle instead of applying that clamp.

These models retain their supplied topology. Bounded bond extensions
do not delete a bond, remove higher-order interactions or assign a
reactive force field. Main angular terms can remain active on a
stretched chain. Separate [Morse bonds](native-coverage.md) can provide
the intended radial bond energy. General topology-changing reactions
remain separate functionality.

## Imported systems and continuation

```text
"system": {"file":"molecule.data", "atom_style":"full"},
"potentials": [{"style":"class2xe_angles", "topology":"system",
                "lammps_coefficients":"class2xe"}]
```

For `class2_p6_angles`, select `lammps_coefficients="class2/p6"`.
The XE dihedral uses `"class2xe"`. Imports include all corresponding
main and cross coefficient sections and convert angle/phase degrees
to radians. The Python equivalent is
`data.class2_parameters("Angles", "class2xe")`, combined with
`data.rows("Angles")`. Selected numeric or labeled topology types
follow the existing [system import](system-import.md) rules.

Native specifications and checkpoints embed all coefficients and topology.
Scalar and NumPy point/sphere/ellipsoid runs support NVE, NVT, NPT and
Langevin baths. Saved protocols continue after their original system
and JSON files are removed. Existing checkpoint versions remain valid.

## Validation and references

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.class2_extended --lmp /path/to/lmp \
  --out /tmp/class2-extended-results
python3 -m unittest tests.test_class2_extended -v
```

The [archived benchmark](../benchmarks/results/class2-extended/README.md)
contains 51 matched source controls and 867 frames. Each main/cross term
is isolated, then combined, under NVE/NVT/NPT; stretched geometries test
the nonlinear extension. Independent references check 36 angular
polynomials/exponentials and 24 full torsion energies with endpoint
work. All three models show second-order energy refinement. Eighty-seven
saved trajectories continue exactly, including finite particles and all
four bath choices. Tests also cover every Cartesian/cell derivative,
the saturation and vanishing-extension limits, invalid input and
deleted-file staged import.

Manuals and source use LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

- [Angle Class II extensions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_class2.rst)
  and [dihedral Class II extensions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_class2.rst).
- `src/CLASS2/angle_class2xe.cpp` and `dihedral_class2xe.cpp`;
  `src/MOFFF/angle_class2_p6.cpp`, including coefficient order,
  energy/force evaluation and written molecular-data sections.
