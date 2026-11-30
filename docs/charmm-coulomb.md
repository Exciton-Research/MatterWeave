# CHARMM switched and implicit charges

`CharmmCoulomb` / `charmm_coulomb` supplies the finite-range charge forces
of source `lj/charmm/coul/charmm` and its `/implicit` variant. Compose it
with [`CharmmLennardJones`](charmm.md) for the ordinary LJ contribution.
`CharmmImplicitDihedrals` / `charmm_implicit_dihedrals` supplies the implicit
variant's weighted 1-4 terms. Examples cover the
[ordinary](../examples/charmm-coulomb.json) and
[implicit](../examples/charmm-coulomb-implicit.json) forms.

```python
from matterweave import CharmmCoulomb

explicit = CharmmCoulomb(inner=1.4, cutoff=3.2, dielectric=2.3)
implicit = CharmmCoulomb(1.4, 3.2, 2.3, implicit=True)
```

Charges are read from the current State/Frame on every evaluation. The
native Coulomb conversion constant is one; `dielectric` divides energies,
forces and virials. Source physical units require their corresponding
charge/conversion scaling. The implicit form's 1/r^2 energy implements
the source distance-dependent dielectric convention in the chosen units.

## Switch and conservative energies

Define S=1 below the inner cutoff, S=0 at/beyond the outer cutoff, and
between them

```text
t = (cutoff^2-r^2)/(cutoff^2-inner^2)
S = t^2*(3-2*t)
```

For unit charge product before dielectric scaling, the **explicit**
source force is `S/r^2`. Its reported energy is `S/r`, whose derivative
also contains the switch derivative and therefore differs from that force.
Native evaluation preserves the source force and uses the integral

```text
E(r) = integral from r to cutoff of S(u)/u^2 du
F(r) = S(r)/r^2
```

Below the inner cutoff this equals `1/r-1/inner+E(inner)`. With inner zero
the switched primitive is used for every positive separation. A finite
power primitive covers wide windows; a convergent endpoint series retains
the cubic vanishing of energy near cutoff and narrow switching intervals.
Energy and force are exactly zero at cutoff.

For **implicit** solvent, the source pair energy and full force derivative
are already consistent:

```text
E(r) = S(r)/r^2
F(r) = 2*S(r)/r^3-S'(r)/r^2
```

Both formulas multiply `charge[i]*charge[j]/dielectric` and the Coulomb
molecular/image weight. These are pair-only energies, without charge-square
self or reciprocal contributions. An isolated open-cell charge has zero
interaction energy. Nonzero charged overlaps are rejected; a zero charge
product or zero molecular weight disables that pair.

Inner cutoff must be finite and nonnegative and below the positive outer
cutoff. Dielectric must be positive; `implicit` is a boolean. Search accepts
`auto`, `all` or `cell`. `cutoff_mode` accepts `none`, `energy_shift` and
`force_shift`, which coincide because endpoint energy/force are already zero.

## Implicit 1-4 terms

Use `CharmmImplicitDihedrals` with the implicit kernel. Its topology,
Fourier coefficients, LJ14 assignments, mixing and dielectric follow the
ordinary CHARMM torsion class. Fourier and LJ14 contributions retain their
parent laws. The implicit 1-4 charge contribution is

```text
E14 = weight*qi*qj/(2*dielectric*r^2)
F14 = weight*qi*qj/(dielectric*r^3)
```

The source torsion computes that force but reports twice this charge
energy. Native energy is its conservative integral. The ordinary
`CharmmDihedrals` class retains bare 1/r charges and its original arithmetic.
Both 1-4 forms remain uncut and use connected molecular coordinates.
The examples exclude ordinary pairs at molecular bond distances 1-3;
torsions supply the weighted 1-4 contributions.

## Composition, import and continuation

`special_bonds.coul` weights the complete ordinary charge law; LJ weights
remain independent. `RadialMixture` accepts typed uniform children.
`PeriodicImages` supports both charge forms, including self-image cell
work and translated molecular exclusions. `TIP4PCharges` accepts either
kernel or its image wrapper, pulling site forces back to the original
oxygen/hydrogen geometry. Cartesian derivatives verify this composition.

Source pair-coefficient imports accept `lj/charmm/coul/charmm` and
`lj/charmm/coul/charmm/implicit` as CHARMM LJ/14 rows. Their global charge
switch parameters belong to a separate explicit `charmm_coulomb` entry.
Imported implicit torsions select `charmm_implicit_dihedrals`,
`topology="system"` and `lammps_coefficients="charmm"`; LJ14 coefficients
can be loaded from the imported pair rows as for ordinary CHARMM torsions.
Native angles/phases remain radians.

All coefficients, molecular weights, charge arrays, kernel choices and
protocol/bath phase embed in checkpoints. Original files can be deleted
before continuation. Scalar evaluation uses the standard library; NumPy
runs support NVE/NVT/NPT and Langevin baths, including sphere/body rotations.
Existing charge-equilibration composition guards see both new models as
charge-dependent energies.

## Source audits and validation

The [benchmark](../benchmarks/charmm_coulomb.py) retains 66 matched source
controls, 642 source frames and 68 exact continuations. Cases cover both
kernels, two dielectrics, molecular weights, different LJ/charge switching
intervals, full CHARMM torsion/LJ14 compositions, inner-zero kernels,
switch/cutoff edges and primitive images against 64 source particles.

Raw source energy differences reach `.7442406174`. Independent 80-digit
force integrals and the analytic half-energy correction for implicit 1-4
terms reconcile energies within `4.89e-15`; no force corrections are used.
Maximum force and pressure differences are `1.69e-14` and `1.74e-17`.
Forty independent Decimal kernel checks, including narrow windows, agree
within `4.29e-16` scaled error. NVE refinement ratios range from
`3.9997772` to `4.0001084`.

Two separate source energy-derivative audits record the discrepancies
directly. An explicit-switch source force `-.011866516` differs from its
negative energy derivative `-.055677403`; the native energy derivative
matches that force within `2.35e-13`. An isolated implicit 1-4 source force
`-.042045510` is half its negative energy derivative `-.084091020`;
the native half-energy derivative agrees within `2.75e-12`.
[Measurements, audits and portable decks](../benchmarks/results/charmm-coulomb/README.md).

All 36 source trajectories continue exactly. Thirty-two native controls
include point/sphere/oriented-body compositions and TIP4P projection under
four baths. Tests check every Cartesian/nine affine derivative, live
charges, image exclusions, implicit 1-4 identities, imports and deleted-file
protocols. A direct old/new installed-package regression retains bitwise
ordinary CHARMM evaluations and NVE/NVT/NPT trajectories.

Consulted the [CHARMM manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_charmm.rst),
the [explicit charge switch](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_lj_charmm_coul_charmm.cpp),
the [implicit pair](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/pair_lj_charmm_coul_charmm_implicit.cpp)
and [CHARMM torsion](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/dihedral_charmm.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`. No source code is changed.
