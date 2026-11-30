# Cosine-squared adhesion and WCA cores

`CosineSquaredPair` / `cosine_squared_pair` implements source
`cosine/squared`: a flat adhesive well with a cosine-squared tail and an
optional WCA repulsive core. `CosineSquaredMixture` /
`cosine_squared_mixture` assigns every type pair explicitly. The
[example](../examples/cosine-pair.json) combines soft, core-plus-tail and
pure-WCA rows in one typed system.

```python
from matterweave import CosineSquaredPair

adhesion = CosineSquaredPair(epsilon=.4, sigma=1., cutoff=2.8)
core_and_tail = CosineSquaredPair(.4, 1., 2.8, wca=True)
pure_repulsion = CosineSquaredPair(.4, 1.4, 1.4, wca=True)
```

## Energy and physical limits

Without WCA, energy is `-epsilon` for `r <= sigma`, then
`-epsilon*cos(pi*(r-sigma)/(2*(cutoff-sigma)))^2` up to cutoff.
The inner region has zero force, including at coincident centers. The
minimum-distance parameter `sigma` differs from the zero-crossing sigma
of ordinary LJ. Here it marks the right edge of the flat minimum.

With `wca=True` and `cutoff > sigma`, the inner energy becomes
`epsilon*((sigma/r)^12-2*(sigma/r)^6)`: adding WCA to the flat `-epsilon`
well cancels the WCA energy constant. The same outer cosine tail remains.
At `cutoff == sigma`, only WCA is used, with the added constant:

```text
E = epsilon*((sigma/r)^6-1)^2
F = 12*epsilon/r*(sigma/r)^6*((sigma/r)^6-1)
```

Thus pure WCA has minimum zero at sigma, while a core with an adhesive
tail has minimum `-epsilon`. Both are zero beyond their cutoff. Energy
and force join continuously; second derivatives need not match. Negative
epsilon is allowed, as in the source, and reverses the energy/force signs.
Zero epsilon disables the law, including at overlap. A nonzero WCA core
rejects coincident included centers.

`sigma` and `cutoff` must be finite and positive. A tail requires
`cutoff > sigma`; equality is accepted only with WCA. `wca` is a boolean.
`cutoff_mode` accepts `none`, `energy_shift` and `force_shift`, which are
equivalent because energy/force are already zero at cutoff. No long-range
tail correction is added.

## Stable limits and source rounding

The outer energy uses the equivalent sine of the remaining distance to
cutoff. Its force uses the smaller distance to either endpoint, retaining
small values at both joins. The WCA core evaluates `(sigma/r)^6-1` with
`expm1(6*log1p((sigma-r)/r))`. Factoring its squared energy retains the
positive double root instead of subtracting nearly equal finite terms.

For `epsilon=.4, sigma=cutoff=1.4`, the nearest representable distance
below cutoff has native energy `3.62232e-31`; the pinned source direct
subtraction gives `-5.55112e-17`. Both give exactly zero at cutoff.
The raw source energy and force remain recorded; no source code is changed.
Three independent 80-digit endpoint checks verify the native small energy
and force to relative error at most `5.56e-16`.

## Explicit types, molecular weights and files

Mixture rows are `[type1,type2,epsilon,sigma,cutoff,wca]`, with an optional
final flag defaulting to false. Every pair among the declared types must
be provided, including cross pairs. **Mixing is unsupported**, matching
the source style. Different rows may select different core/tail forms.
Set search and molecular `special_bonds.lj` weights on the outer mixture.
Weights multiply the complete energy and force. `RadialMixture` accepts
uniform children; `PeriodicImages` supports both forms, self-image work
and translated molecular exclusions.

`LammpsData.pair_coefficients("cosine/squared", cutoff=...)` reads source
epsilon/sigma rows with optional row cutoff and trailing `wca`. A missing
row cutoff needs the positive global fallback. Diagonal source rows do
not infer missing unlike interactions. Complete PairIJ tables can import
directly into `CosineSquaredMixture`.

JSON systems select `cosine_squared_mixture` with
`lammps_coefficients="cosine/squared"` and optional fallback `cutoff`.
Coefficients, flags, topology and bath/protocol phase are embedded in
checkpoints. Source data and run files may be deleted before continuation.
Scalar evaluation uses the standard library. NumPy runs support NVE,
NVT, NPT and Langevin baths, including sphere and oriented-body rotations.

## Validation and references

The [benchmark](../benchmarks/cosine_pair.py) records 53 source controls,
373 source frames and 32 exact continuations. Four uniform profiles cover
soft adhesion, core-plus-tail, pure WCA and negative strength under
NVE/NVT/NPT. Typed controls include fractional molecular weights. Static
controls cover soft overlap, both sides of sigma, exact/near cutoff and
primitive image cells against 64-particle source supercells. Inward and
outward cutoff-crossing trajectories also continue exactly.

Maximum source force, energy and pressure differences are `2.99e-13`,
`4.67e-14` and `2.23e-15`. Twenty independent analytic profile values
agree within `6.42e-16` scaled error. NVE refinement ratios are
`4.0001787` and `4.0000449`. All 20 source trajectories and 12 native
point/sphere/oriented-body controls continue exactly under the tested
baths. Tests add all Cartesian/nine affine derivatives, stable WCA
endpoints, ignored zero-strength cores, explicit-type validation, source
flags/fallbacks and deleted-file staged protocols.
[Measurements and portable source decks](../benchmarks/results/cosine-pair/README.md).

Consulted the [cosine-squared manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_cosine_squared.rst)
and [`PairCosineSquared`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_cosine_squared.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`, including the
special WCA-only offset and explicit-coefficient requirement.
