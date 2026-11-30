# Custom pair energies

`ExpressionPair` / `expression_pair` evaluates a user-defined central
pair energy and its analytic radial derivative. It supports typed
assignments through `RadialMixture`, molecular weights, periodic image
sums and exact continuation. The [complete example](../examples/pair-expressions.json)
uses three different formulas in a two-type mixture.

```python
from matterweave import ExpressionPair, RadialMixture

pair = ExpressionPair("k*(r-r0)^2; r0=1.1", cutoff=2.8,
                      parameters=(("k",.4),), cutoff_mode="energy_shift")
table = RadialMixture(((1,1,pair), (1,2,pair), (2,2,pair)))
```

`r` is the absolute center distance and `rc` is the pair cutoff.
The formula gives energy directly; radial force is its negative
derivative. Named finite parameters and semicolon definitions use the
existing [mathematical expression syntax](expression-walls.md), including
`^`/`**`, standard functions, `pi` and `e`. Input is parsed as mathematics;
it does not execute Python code. This model supports ordinary static
distance formulas. [Charge and radius expression variants](particle-expressions.md)
add current particle inputs with their source weight conventions.
[Screened nuclear `zbl()` formulas](zbl-expressions.md) add the source
collision kernel with explicit unit scaling and analytic chain derivatives.

## Cutoffs, domains and weights

`cutoff_mode` is `"none"` (default), `"energy_shift"`, or `"force_shift"`.
The energy shift subtracts `E(rc)`. Force shifting also adds
`(r-rc)*F(rc)` to energy and subtracts `F(rc)` from radial force.
The force-shift mode is a native extension beyond source `pair_style lepton`.
`search` accepts `"auto"`, `"all"` or `"cell"`.

Unshifted expressions are evaluated only at sampled pair distances.
For example `log(rc-r)` is valid inside its cutoff without being defined
at `rc`. Energy shifting requires a finite cutoff value; force shifting
also requires a finite cutoff derivative.
Active overlaps are accepted only when the formula has a finite value
and zero radial derivative there; otherwise their force direction is
undefined. Domain errors and nonfinite energy, force or virial fail
explicitly. Discontinuous user formulas retain their own discontinuities.

Molecular `special_bonds.lj` weights multiply the complete shifted
energy and force. `PeriodicImages` includes every image inside the
cutoff, including self-image cell work with zero owner force.
Use `ImageSpecialBonds` for image-resolved exclusions.

## Typed tables and source import

`RadialMixture` accepts expression children as objects or specifications
`{"style":"expression_pair","expression":"...",...}`. Every type
pair is explicit; there is no automatic mixing for arbitrary formulas.
Set search and molecular weights on the outer table. Each child retains
its own formula, parameters, cutoff and shift. Different radial laws may
also be combined in the same table.

`LammpsData.radial_pairs("lepton", cutoff=..., cutoff_mode=...)` reads
source `Pair Coeffs` or `PairIJ Coeffs`. Rows contain a quoted expression
and optional cutoff; a positive fallback cutoff is required for rows
without one. In JSON runs with an imported system, use
`style="radial_mixture"`, `lammps_coefficients="lepton"` and optional
fallback `cutoff`. Native import accepts quoted whitespace. Portable
source benchmark coefficient data condense that whitespace.

The native `rc` variable is an extension: source Lepton requires its
cutoff constant to be defined explicitly under an ordinary formula name.
Keep source-compatible definitions under names other than reserved native
coordinates. LAMMPS runtime variable substitution is not executed.

Expressions, parameters, typed tables, exclusions and bath/protocol phase
are embedded in checkpoints. Original files can be removed after loading.
Point, sphere and ellipsoid dynamics support NVE, NVT, NPT and Langevin
baths. Scalar evaluation uses the standard library; array dynamics and
checkpoints require NumPy. Tail corrections and rRESPA splitting are not
implemented for this model.

## Validation and references

The [benchmark](../benchmarks/pair_expression.py) retains 25 unchanged
source controls, 409 frames and 48 exact continuations. It covers uniform
and typed laws, both source shift modes, fractional molecular weights,
imported coefficients, NVE/NVT/NPT and primitive self images compared
with 64 explicit source particles. Twenty-seven independent radial
checks agree within `2.23e-16`. NVE drifts decrease fourfold under
timestep halving. Tests also check Cartesian/nine affine derivatives,
domains, overlap limits, image exclusions, cutoff fallbacks and
deleted-file protocol continuation.
[Measurements and portable decks](../benchmarks/results/pair-expressions/README.md).

Consulted [Lepton pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lepton.rst)
and [`PairLepton`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/LEPTON/pair_lepton.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`. No source code is changed.
