# Additional proper torsion laws

Six typed proper-torsion models add cosine polynomials, wrapped quadratic
restraints, helical wells, restricted MARTINI torsions and normalized
exponential cosine wells. They reuse the native signed dihedral geometry
and supply analytic Cartesian forces and complete cell work. The
[complete example](../examples/proper-torsions.json) combines all six on a
synthetic chain to demonstrate additive composition; it is not a molecular fit.

Every `dihedrals` row is `[i,j,k,l,type]` with four distinct persistent IDs.
Full chain reversal preserves the signed angle. Native angles and phase
targets are radians, with cis equal to zero. Different types can add
terms to the same chain; an identical chain/type repeated in one model
is rejected. Charges, LJ parameters and exclusions are separate models.

| Class / run-file style | Native coefficient row after `type` | Energy |
| --- | --- | --- |
| `MultiHarmonicDihedrals` / `multi_harmonic_dihedrals` | `A0,A1,A2,A3,A4` | `sum(Ai*cos(phi)**i)` |
| `NHarmonicDihedrals` / `nharmonic_dihedrals` | `A0,...,An` | Same polynomial with any nonempty coefficient row |
| `QuadraticDihedrals` / `quadratic_dihedrals` | `K,phi0` | `K*wrap(phi-phi0)**2` |
| `HelixDihedrals` / `helix_dihedrals` | `A,B,C` | `A*(1-cos(phi))+B*(1+cos(3*phi))+C*(1+cos(phi+pi/4))` |
| `CosineSquaredRestrictedDihedrals` / `cosine_squared_restricted_dihedrals` | `K,phi0` | `K*(cos(phi)-cos(phi0))**2/sin(phi)**2` |
| `CosineShiftExpDihedrals` / `cosine_shift_exp_dihedrals` | `Umin,phi0,a` | `-Umin*expm1(a*b)/expm1(a)`, `b=(1+cos(phi-phi0))/2` |

All coefficients must be finite. Quadratic `K` is nonnegative. Other
amplitudes retain the source's signed-coefficient allowance. For an
ordinary exponential well, choose positive `Umin`; its minimum is
`-Umin` at `phi0` and its maximum is zero at the opposite angle.
The existing `TypedDihedrals` and `FourierDihedrals` already support
ordinary Fourier sums, including source `fourier` coefficient import.

```python
from matterweave import NHarmonicDihedrals, QuadraticDihedrals

chain = ((0,1,2,3,1),)
polynomial = NHarmonicDihedrals(chain, ((1,.2,-.3,.1,.4,-.15,.07),))
restraint = QuadraticDihedrals(chain, ((1,.4,-.3),))
```

## Angles, poles and numerical limits

Polynomial energies use simultaneous Horner evaluation of the value
and derivative, with no division by `sin(phi)`. Helix forces use the
signed analytic derivative, including exactly planar cis/trans chains.
All nonconstant torsions require two defined bond planes; collinear
bond planes fail explicitly. Constant polynomials and zero-amplitude
laws bypass that unnecessary geometry requirement.

Quadratic differences wrap to the nearest value in `[-pi,pi]`. The
energy has a cusp exactly opposite its target; native evaluation rejects
that undefined force. Targets are reduced modulo `2*pi`, including
inputs spanning multiple turns. Source only adjusts the difference once;
native reduction supports any equivalent finite target.

Restricted torsions generally have poles at zero and pi. They are
rejected at those exact angles. For target zero or pi respectively,
one pole is removable and native evaluation supplies the continuous
zero energy/force limit there. Half-angle expressions preserve behavior
near the removable minimum. A small nonzero target remains a true pole
even when its floating-point cosine rounds to one. Source divides by
`1-cos(phi)**2` without these removable-limit treatments.

The exponential law uses the exact normalized expression for positive,
negative and zero shape `a`. Its continuous zero-shape limit is
`-Umin*b`, and its torque is the exact energy derivative. `expm1`
preserves small shapes; scaled negative exponentials avoid overflow for
large positive shapes. Independent 80-digit controls cover shapes from
`-1000` to `1000`, including zero, `+/-1e-14` and `+/-0.0005`.

## Source exponential small-shape discrepancy

For `abs(a)<.001`, the pinned source uses a first-order energy expansion
and a force expression that is not its derivative. With
`c=cos(phi-phi0)`, it reports

```text
E_source = -.125*Umin*(1+c)*(4+a*(c-1))
torque_source = .5*Umin*(-sin(phi-phi0)+.5*a*c)
```

At the well minimum with `Umin=.4` and `a=.0005`, source torque is
`5e-5`, while the derivative of its energy is zero. The archived three
unchanged source probes reproduce this directly. Native evaluates the
exact manual potential and its conservative derivative at every shape,
so neither raw force nor raw energy equality is claimed in that source
branch. The benchmark records raw differences and independently computed
same-coordinate corrections for both energy and torque.

The dihedral CPU, OpenMP and KOKKOS variants contain the same expression.
The related angle implementations were inspected too: their small-shape
force includes the sine factor and follows their truncated energy.
No source code is changed. Source quadratic/helix implementations also
clamp small sines when constructing forces; native uses the exact
signed-angle geometry instead, without that planar force clamp.

## Import and continuation

All six styles support `topology="system"` or selected topology types,
with matching `lammps_coefficients`:
`"multi/harmonic"`, `"nharmonic"`, `"quadratic"`, `"helix"`,
`"cosine/squared/restricted"`, or `"cosine/shift/exp"`.
Source degrees convert to radians. Source nharmonic's leading count is
validated and removed; native infers the count from its flat row.
Incompatible selected styles fail before a run starts.

Models, imported coefficients and topology are embedded for exact
checkpoint/protocol continuation. Source files can be removed after
loading. Point, sphere and ellipsoid centers support NVE, NVT, NPT
and Langevin baths. Rotations remain independent of these center-only
torsions. Scalar evaluation needs only the standard library.

## Validation and references

The [benchmark](../benchmarks/dihedral_models.py) retains 63 unchanged
source controls, 543 frames and 102 exact continuations. It covers all
six laws, both handednesses, NVE/NVT/NPT, positive/negative/zero and small
exponential shapes, and the source discrepancy audit. Thirty independent
manual energy/endpoint-work checks agree within `1.78e-15`. Conservative
energy drifts fall approximately fourfold under timestep halving.
[Measured differences and portable decks](../benchmarks/results/proper-torsions/README.md).

Consulted manuals and corresponding implementations at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[multi/harmonic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_multi_harmonic.rst),
[nharmonic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_nharmonic.rst),
[quadratic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_quadratic.rst),
[helix](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_helix.rst),
[restricted cosine](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_cosine_squared_restricted.rst),
and [exponential cosine](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_cosine_shift_exp.rst).
Source files are `src/MOLECULE/dihedral_multi_harmonic.cpp` and the
corresponding `src/EXTRA-MOLECULE/dihedral_*.cpp` files. The
[exponential implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/dihedral_cosine_shift_exp.cpp)
contains the audited small-shape branch.
