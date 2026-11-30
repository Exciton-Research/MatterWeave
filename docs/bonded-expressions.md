# User-defined bonded energies

`ExpressionBonds`, `ExpressionAngles` and `ExpressionDihedrals` evaluate
custom mathematical energies and their analytic derivatives. They provide
typed topology, complete cell work, source Lepton coefficient import and
exact continuation. The [complete example](../examples/bonded-expressions.json)
combines custom bond, bending and torsion formulas.

| Class / run-file style | Topology row | Coefficient row | Formula coordinate |
| --- | --- | --- | --- |
| `ExpressionBonds` / `expression_bonds` | `i,j,type` | `type,r0,expression` | `r=distance-r0` |
| `ExpressionAngles` / `expression_angles` | `i,j,k,type` | `type,theta0,expression` | `theta=angle-theta0`, radians |
| `ExpressionDihedrals` / `expression_dihedrals` | `i,j,k,l,type` | `type,expression` | `phi` in `[0,2*pi)` |

```python
from matterweave import ExpressionBonds, ExpressionAngles, ExpressionDihedrals

bond = ExpressionBonds(((0,1,1),), ((1,.9,"k*r^2+.2*r^3; k=.4"),))
angle = ExpressionAngles(((0,1,2,1),), ((1,1.1,".4*theta^2"),))
torsion = ExpressionDihedrals(
    ((0,1,2,3,1),), ((1,".3*(1+cos(2*phi-.4))+.1*sin(phi)"),)
)
```

Particle IDs are persistent and distinct within a topology row; full
reversal preserves the geometry. Each type has its own expression and
reference. References are arbitrary finite coordinate origins, including
negative values; a custom formula need not minimize at its origin.
No stiffness factor or force-field assignment is inferred.

## Coordinates and energy offsets

Bond and angle expressions use displacement from their supplied reference,
following source Lepton. The formula variable is not the absolute bond
distance or absolute bend. `auto_offset=True` is the default for these
two models: subtract the formula value at coordinate zero. This changes
only energy. `auto_offset=False` retains the original formula energy and
allows formulas whose value is undefined at zero but defined throughout
the actual sampled domain. Force evaluation still requires a finite
value and derivative at every sampled coordinate.

Torsions have no automatic offset or reference-coordinate field. Source
Lepton uses the positive `0..2*pi` angle branch; native follows it.
A conventional signed angle `-.7` is therefore supplied to the formula
as `2*pi-.7`. This differs from the signed branch used by several other
native proper laws. Choose a periodic formula when continuity across that
branch is required; an arbitrary nonperiodic formula can have a jump.
Angle/dihedral formulas and their derivatives always use radians.

At coincident bond centers or collinear angle arms, a nonzero radial or
angular derivative gives an undefined Cartesian force and is rejected.
Zero derivatives have the defined zero-force limit. Nonconstant torsions
require two defined bond planes. Coordinate-independent formulas bypass
unnecessary geometry and retain their constant energy.

## Mathematical syntax

The existing [restricted expression syntax](expression-walls.md) supports
arithmetic, powers `^` or `**`, named finite `parameters`, constants
`pi` and `e`, listed mathematical functions and semicolon definitions.
For example, use `parameters=(("k",.4),)` with formula `"k*r^2"`, or
embed `"k*r^2; k=.4"`. Definitions can refer to other definitions but
cannot form cycles. Names, function arities, finite values and formula
size are validated. Mathematical expressions do not execute Python code.

The active coordinate is `r`, `theta` or `phi` as shown above. Bonded
models have no `rc` cutoff variable. There is no implicit bond/angle
cutoff; a formula may express a piecewise law with supported functions.
The derivative follows the selected piece. Nonsmooth formulas retain
their own discontinuities and mathematical domain restrictions.
LAMMPS runtime variable substitution is not executed; use explicit static
named parameters or formula definitions.

## Import, composition and continuation

With an imported molecular system, select `topology="system"` or specific
topology types and `lammps_coefficients="lepton"`. Bond/angle source
coefficient rows contain reference then expression; angle reference
degrees convert to radians. Torsion rows contain the expression alone.
Quoted formulas with whitespace are accepted by the native importer.
Portable source benchmark data condense formula whitespace because
source coefficient-section tokenization differs from command parsing.
Choose `auto_offset=False` explicitly for source `no_offset` behavior;
that global source setting is not encoded in a coefficient data section.

Expressions, named parameters, topology and bath/protocol phase are
embedded in checkpoints. Original files can be removed after loading.
Point, sphere and ellipsoid centers support NVE, NVT, NPT and Langevin
baths, including composition with existing contact memory. Scalar
evaluation uses the standard library; array/checkpoint runs require NumPy.

## Validation and references

The [benchmark](../benchmarks/bonded_expressions.py) retains 41 unchanged
source controls, 425 frames and 60 exact continuations. It covers all
three geometries, offsets, quoted imports, named parameters, negative
coordinate origins, both torsion handednesses and NVE/NVT/NPT.
Independent closed energies and torsion work agree within `2.23e-16`.
NVE drift decreases fourfold under timestep halving. Tests also cover
Cartesian/all nine affine derivatives, molecular image changes, singular
limits, malformed formulas and deleted-file protocol restart.
[Measurements and portable decks](../benchmarks/results/bonded-expressions/README.md).

Consulted manuals and corresponding `src/LEPTON/*_lepton.cpp`
implementations at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[bond](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_lepton.rst),
[angle](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_lepton.rst),
and [dihedral](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dihedral_lepton.rst).
[`DihedralLepton::get_phi`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/LEPTON/dihedral_lepton.cpp)
defines the positive torsion branch. Native uses its own expression
evaluator and analytic differentiation, without the Lepton dependency.
