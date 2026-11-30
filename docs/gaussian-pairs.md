# Gaussian wells and hydration barriers

`GaussianPair` / `gaussian_pair` implements source `pair_style gauss`.
`GaussianBarrier` / `gaussian_barrier` implements source `gauss/cut`.
`GaussianMixture` / `gaussian_mixture` adds signed type mixing, explicit
cross overrides and source coefficient import. All support scalar forces,
full cell work, molecular/image weights, point/sphere/ellipsoid dynamics
and exact checkpoint continuation. The [well example](../examples/gaussian-pairs.json)
and [barrier example](../examples/gaussian-barriers.json) contain complete
two-type runs.

```python
from matterweave import GaussianPair, GaussianBarrier, GaussianMixture

well = GaussianPair(amplitude=.4, decay=.8, cutoff=3.2)
barrier = GaussianBarrier(integral=.4, center=1.1, width=.5, cutoff=3.2)
table = GaussianMixture(((1,1,.4,.8,2.7), (2,2,-.7,1.3,3.2)),
                        method="well", mix="arithmetic")
```

## Energies, parameters and limits

The unshifted pair energies and radial forces are

```text
GaussianPair:
  E(r) = -A*exp(-B*r^2)
  F(r) = 2*B*r*E(r)

GaussianBarrier:
  x = (r-center)/width
  E(r) = H/(sqrt(2*pi)*width)*exp(-x^2/2)
  F(r) = x/width*E(r)
```

`amplitude=A` has energy units and `decay=B` has inverse squared length
units. Both may be finite signed or zero values, following source input.
Positive `A,B` give an attractive well. Negative `A` reverses the energy;
negative `B` gives a growing exponential within the finite cutoff.
Zero `B` gives constant energy `-A` and zero force.

`integral=H` has energy times length units, `center` has distance units,
and `width` is a finite positive distance. `H` and `center` may be finite
signed values. `H` controls the normalized one-dimensional Gaussian
amplitude; the actual peak energy is `H/(sqrt(2*pi)*width)`.

`cutoff_mode` accepts `none` (default), `energy_shift` and `force_shift`.
Energy shifting subtracts `E(rc)`; force shifting additionally adds
`(r-rc)*F(rc)` and subtracts `F(rc)` from force. Both source styles
implement energy shifting, although the manual's shift paragraph names
only `gauss/cut`. Force shifting is a native extension. No tail correction
is added. `search` accepts `auto`, `all` or `cell`.

Smooth overlaps have zero force: wells and zero-center barriers accept
coincident centers in unshifted/energy-shifted form. A nonzero-center
barrier generally has an undefined direction at overlap and is rejected.
Force shifting can likewise introduce a nonzero overlap slope. The normal
radial overlap rule rejects such cases. A zero-amplitude law has zero
energy and force.

Logarithmic evaluation avoids premature overflow of peak prefactors and
preserves finite radial forces even when the energy has underflowed.
Actual energy/force outside the finite numeric range fails explicitly.

## Signed type mixing

Mixture rows are `[type1,type2,A,B,cutoff]` for `method="well"`, or
`[type1,type2,H,center,width,cutoff]` for `method="barrier"`. Each declared
type requires a diagonal row. An explicit cross row overrides automatic
mixing. Supported `mix` values are `geometric`, `arithmetic` and
`sixthpower`. The source manual lists the first two; the implementation
also accepts the third, which is independently compared here. Set search
and molecular weights on the outer table.

Well mixing uses geometric means of absolute amplitudes. The result is
negative if either diagonal amplitude is negative. Convert each decay
to `s=sqrt(.5/abs(B))`, mix `s` as a distance, then set
`abs(Bij)=.5/sij^2`. The mixed decay is negative only when both diagonal
decays are negative. Zero diagonal decay requires an explicit cross pair.
These are the actual source coefficient rules, including signed decays;
the manual's informal conversion-back wording is not used as a formula.

Barrier mixing uses the geometric mean of absolute `H`, with a negative
result only if both diagonal `H` values are negative. Centers, widths and
cutoffs use the selected distance rule. Geometric mixing of opposite-sign
centers has no real result and requires arithmetic mixing or an explicit
cross pair. Two negative centers give their positive geometric distance
mean, following the source square-root product.

For `sixthpower`, the absolute amplitude mean is additionally multiplied
by `2*s1^3*s2^3/(s1^6+s2^6)`, using the converted well widths above or
the two barrier widths. Widths, center magnitudes and cutoffs use the
sixth-power distance mean. The same amplitude/decay sign rules apply.
The width factor is combined with amplitudes in logarithms so a small
factor does not erase a finite result; an independent test retains mixed
amplitude `2e-150` from amplitudes `1e300` and a width ratio `1e-150`.

Molecular `special_bonds.lj` weights multiply the complete shifted energy
and force. `PeriodicImages` includes every image and self-image cell work;
use `ImageSpecialBonds` for translated exclusions. `RadialMixture` may
combine well and barrier children with other supported radial laws.

## Occupancy, import and continuation

`GaussianPair.occupancy(state)` and well-mixture `occupancy(state)` count
unordered pairs inside their own cutoffs with `r^2 < .5/B`. Negative
decays contribute zero; zero decay uses an infinite threshold. The count
is geometric and is not multiplied by molecular weights or amplitude.
It describes the current minimum-image configuration. Source's extra
occupancy counter tests the force-maximum radius before checking cutoff,
so it can also depend on neighbor padding if that radius exceeds cutoff.
Native occupancy explicitly restricts the count to active cutoff geometry.
The matched source control keeps the force maximum inside cutoff.

`LammpsData.pair_coefficients("gauss", cutoff=...)` and
`pair_coefficients("gauss/cut", cutoff=...)` read source diagonal or
`PairIJ Coeffs`. A missing row cutoff needs a positive fallback. In a JSON
run with an imported system select `gaussian_mixture` and
`lammps_coefficients="gauss"` or `"gauss/cut"`. The method is inferred
and a conflicting explicit method is rejected. Signed coefficients,
mixing, shifts and explicit overrides are embedded in checkpoints.
Original data and protocol files may be deleted after loading.

## Validation and references

The [reproducible benchmark](../benchmarks/gaussian_pairs.py) retains
91 unchanged source controls, 1,435 source frames and 108 exact continuations.
It covers uniform/typed laws, all three mixing rules, explicit overrides,
both source shift modes, fractional weights, NVE/NVT/NPT, primitive
cells against 64 source particles, zero/negative decay, signed centers
and integrals, and occupancy. Maximum force and energy differences are
`2.00e-15` and `2.34e-15`. Twenty-four independent radial checks agree
within `8.33e-17`. NVE drift refinement ratios range from `3.99996`
to `4.00000`. Tests also check all Cartesian/nine affine derivatives,
smooth overlaps/cusps, high-precision extreme tails, image exclusions,
coefficient fallbacks and deleted-import continuation.
[Measurements and portable decks](../benchmarks/results/gaussian-pairs/README.md).

Consulted the [Gaussian pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_gauss.rst),
[`PairGauss`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_gauss.cpp),
[`PairGaussCut`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_gauss_cut.cpp)
and [shared mixing functions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
