# Screened nuclear collision formulas

All three [pair expression variants](particle-expressions.md) support
`zbl(zi,zj,r)`, the unswitched Ziegler-Biersack-Littmark nuclear repulsion.
It composes with the ordinary expression functions, analytic distance
derivatives, typed tables, molecular/image weights and cutoff shifts.
The [complete example](../examples/zbl-expressions.json) specifies a
two-type table with explicit nuclear charges.

```python
from matterweave import ExpressionPair

pair = ExpressionPair("zbl(6,8,r)", cutoff=3.2,
                      cutoff_mode="force_shift")
```

The native function is

```text
zbl(zi,zj,r) = zi*zj/r * phi(r/a)
a = .46850 / (zi^.23 + zj^.23)
phi(x) = .18175*exp(-3.19980*x) + .50986*exp(-.94229*x)
       + .28022*exp(-.40290*x) + .02817*exp(-.20162*x)
```

These are the constants of source Lepton's custom function. Nuclear
charges and the distance argument must be finite and positive. Nuclear
arguments must be independent of the expression's radial coordinate;
source Lepton likewise supports only the distance derivative of this
custom function. Constants, parameters and current charge/radius inputs
may supply the nuclear arguments. The distance argument may itself be
a formula; its analytic chain derivative is included. Other expression
families retain their existing function names and do not expose `zbl()`.

## Explicit unit conversion

The function above uses Coulomb prefactor one and an Angstrom length of
one, matching source reduced units. It does not infer units from atomic
numbers or from stored particle charges. To translate a source system,
let `L` be one Angstrom in the chosen distance units and `C` be its
`qqr2e*qelectron^2` Coulomb prefactor. Use

```text
C/L*zbl(zi,zj,r/L)
```

For the pinned source revision:

| Source units | C | L |
| --- | ---: | ---: |
| lj | 1 | 1 |
| metal | 14.399645 | 1 |
| real | 332.06371 | 1 |
| nano | 230.7078669 | .1 |

Supply `C` and `L` as named parameters or semicolon constants. Their
dimensions must match the rest of the formula and the simulation.
ZBL's nuclear prefactor is independent of the charge-expression
dielectric. A separate `qi*qj/r` term still uses the charge variant's
[charge scaling and weights](particle-expressions.md#units-and-current-properties).

The kernel has no intrinsic cutoff switch. The expression's cutoff mode
applies to the complete formula, including ZBL. Source `pair_style zbl`
adds its own polynomial switch between inner and outer radii; that
switch is not implicit in this custom function. [The standalone ZBL models](zbl.md)
supply the complete source switch and diagonal nuclear mixing. Explicit
type pairs are required for formula tables. The native energy/force shifts and current
particle-input rules remain those of the containing pair model.

## Import, continuation and validation

Source `lepton`, `lepton/coul` and `lepton/sphere` coefficient formulas
containing `zbl()` load through the existing pair coefficient import.
Imported formulas keep their literal numeric values; apply the explicit
unit conversion above when the source used another unit system. Formula
text, parameters and all dynamics/protocol phase are embedded in
checkpoints, including deleted-file continuations.

The [reproducible benchmark](../benchmarks/zbl_expression.py) retains
31 unchanged source controls, 283 source frames and 33 exact continuations.
It covers ordinary/charge/sphere formulas, uniform and typed assignments,
fractional molecular weights, both source ordinary shift modes,
NVE/NVT/NPT, three physical unit systems and a primitive cell compared
with 64 source particles. Maximum scaled source difference is `2.07e-14`.
Forty independent 80-digit checks cover nuclear charges from one to 92
and distances `.02` to 100, with relative difference at most `2.43e-14`.
NVE drift refinement ratios range from `4.000007` to `4.000046`.
Tests additionally check Cartesian/nine affine work, nested distance
arguments, live particle inputs, unit scaling, domains and exact bath
and deleted-import continuation.
[Measurements and portable decks](../benchmarks/results/zbl-expressions/README.md).

Consulted the [Lepton pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lepton.rst),
[ZBL manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_zbl.rst),
[`ZBLFunction`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/LEPTON/lepton_utils.cpp),
[shared constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zbl_const.h)
and [source unit conversions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/update.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
