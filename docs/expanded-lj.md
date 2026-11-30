# Expanded Lennard-Jones pairs

`ExpandedLennardJones` / `expanded_lj` evaluates LJ in a shifted radial
coordinate. `ExpandedLennardJonesMixture` / `expanded_lj_mixture` adds
source type mixing, explicit cross overrides and coefficient import.
Both support complete cell work, molecular/image weights, scalar and
array evaluation, point/sphere/ellipsoid dynamics and exact continuation.
The [complete example](../examples/expanded-lj.json) includes positive and
negative radial shifts. A [charged example](../examples/expanded-lj-charges.json)
composes expanded LJ with a separate Ewald model.

```python
from matterweave import ExpandedLennardJones, ExpandedLennardJonesMixture

pair = ExpandedLennardJones(epsilon=.4, sigma=.9, delta=.2,
                           core_cutoff=2.7, cutoff_mode="energy_shift")
table = ExpandedLennardJonesMixture(((1,1,.4,.9,.1,2.7),
                                    (2,2,.7,1.1,-.15,3.2)))
```

## Radial coordinate and cutoff

Let `h=r-delta`. The unshifted laws are

```text
E(r) = 4*epsilon*((sigma/h)^12-(sigma/h)^6)
F(r) = 24*epsilon/h*(2*(sigma/h)^12-(sigma/h)^6)
```

`delta` is a finite signed distance. `sigma` and `core_cutoff` are finite
positive distances; `epsilon` is finite and nonnegative. Source LJ cutoff
coefficients give the **core cutoff**, with actual center cutoff
`R=core_cutoff+delta`. The computed `pair.cutoff` is `R`, including
neighbor searches and cell-size checks. `R` must be finite, positive and
representably greater than `delta`.

Active configurations require `r > delta`, the physical outer branch of
the repulsive core. The native model rejects the singular boundary and
the source algebra's disconnected negative-`h` continuation. Zero epsilon
gives zero energy and force. A negative delta can give a finite overlap
energy, but a nonzero overlap slope still has no direction and is rejected.
`delta=0` reduces to the corresponding ordinary LJ energy and force.

`cutoff_mode` accepts `none` (default), `energy_shift` and `force_shift`.
Energy shifting subtracts the raw energy at `R`, equivalently ordinary
LJ at `core_cutoff`. Force shifting also adds `(r-R)*F(R)` to energy and
subtracts `F(R)` from radial force. Force shifting is a native extension.
`search` accepts `auto`, `all` or `cell`. No tail correction or rRESPA
splitting is added.

## Source offset difference

Plain source `lj/expand` subtracts ordinary LJ evaluated at
`core_cutoff+delta` when `pair_modify shift yes` is selected. Its actual
shifted coordinate at that center cutoff is `core_cutoff`. Thus the
source energy generally has a nonzero endpoint residual. The native
model subtracts the latter energy so its energy reaches zero at cutoff.
Pair forces and their cell work are unchanged by this constant correction.
The plain OpenMP style inherits this initialization; KOKKOS and GPU
initializers call the same base method.

For `epsilon=.4`, `sigma=.9`, `delta=.2`, `core_cutoff=2.7`, the plain
source endpoint residual is approximately `-.0007635443637597345`.
The native energy reaches zero. The benchmark retains raw source energy
and independently adds `LJ(R)-LJ(core_cutoff)` for each active, molecularly
weighted pair. Corrections disappear when a pair crosses cutoff, as
verified under NVE/NVT/NPT.

Source `lj/expand/coul/long` already uses the correct LJ core-cutoff
offset. Its complete finite/long-range charge behavior can be represented
by composing expanded LJ with an explicit native `Ewald` or `PPPM` model.
The benchmark matches source Ewald with identical charges, molecular
weights and real/reciprocal cutoffs. Source's real-space `erfc` polynomial
leaves raw force differences around `1.97e-8`; independent polynomial
corrections reduce same-coordinate force differences to `8.33e-16`.
The native solver retains the mathematical `erfc` and conservative energy.

## Mixing, exclusions and coefficient import

Mixture rows are `[type1,type2,epsilon,sigma,delta,core_cutoff]`.
Every declared type requires a diagonal row. Missing unlike pairs use
the selected `geometric`, `arithmetic` or `sixthpower` source rule for
epsilon, sigma and the **core** cutoff. Delta always mixes arithmetically.
An explicit cross row overrides that pair. Actual center cutoffs are
computed after mixing. `RadialMixture` also accepts expanded LJ children.

`special_bonds.lj` weights multiply the complete shifted energy and force.
Set topology/search on the outer mixture. `PeriodicImages` includes all
images and self-image cell work; use `ImageSpecialBonds` for translated
exclusions. These models use explicit delta coefficients; they do not
derive shifts from current sphere radii.
[Sphere-expanded LJ](sphere-expanded-lj.md) supplies that separate
radius-driven model with changing search bounds and per-particle sizes.

`LammpsData.pair_coefficients("lj/expand", cutoff=...)` reads source
diagonal and `PairIJ Coeffs`. A missing row cutoff requires a positive
core-cutoff fallback. It also accepts `"lj/expand/coul/long"` to read
the **LJ coefficients only**. Add the electrostatic model explicitly.

In a JSON run with an imported system select `expanded_lj_mixture`,
`lammps_coefficients="lj/expand"` or `"lj/expand/coul/long"`, and optional
fallback `cutoff`. Uniform native specifications use the explicit
`core_cutoff` field. Imported rows, shifts, mixing and all bath/protocol
phase are embedded in checkpoints; original files can be removed.

## Validation and references

The [reproducible benchmark](../benchmarks/expanded_lj.py) retains
61 unchanged source controls, 793 source frames and 84 exact continuations.
It covers uniform/typed laws, all three mixing rules, signed/zero delta,
explicit cross assignments, both source shift modes, fractional weights,
NVE/NVT/NPT, cutoff crossings, primitive cells against 64 source particles
and complete Coulomb-long composition. Plain force and independently
corrected energy differences are `4.92e-14` and `1.34e-15`; raw source
energy differences up to `.00641747` are retained. Charged controls record
their raw `erfc` errors and independent corrections separately.
Nine independently integrated force-work checks agree within `2.00e-15`.
NVE refinement ratios range from `3.99804` to `4.00078`.
Tests also check Cartesian/nine affine derivatives, core domains,
zero-expansion identity, coefficient fallbacks, image exclusions and
deleted-import protocol continuation.
[Measurements and portable decks](../benchmarks/results/expanded-lj/README.md).

Consulted the [expanded LJ manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_expand.rst),
[`PairLJExpand`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_lj_expand.cpp),
[`PairLJExpandCoulLong`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_expand_coul_long.cpp),
and the [KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_lj_expand_kokkos.cpp)
and [GPU](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GPU/pair_lj_expand_gpu.cpp)
initialization paths at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
