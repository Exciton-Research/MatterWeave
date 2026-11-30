# Generalized Mie interactions

`Mie` / `mie` supplies a normalized inverse-power pair law;
`MieMixture` / `mie_mixture` adds typed coefficients and source-compatible
mixing. Both provide analytic forces, complete cell work, molecular
weights and [periodic image sums](periodic-images.md).
The [complete example](../examples/mie.json) runs a two-type mixture with
a conservative force shift.

```python
from matterweave import Mie, MieMixture

pair = Mie(epsilon=.4, sigma=.9, repulsive=14.2, attractive=6.3,
           cutoff=2.8, cutoff_mode="energy_shift")
mixture = MieMixture(
    ((1,1,.4,.9,14.2,6.3,2.8), (2,2,.7,1.1,10.5,4.5,3.2)),
    mix="arithmetic", cutoff_mode="energy_shift",
)
```

## Normalization and numerical conventions

For repulsive power `n` and attractive power `m`,

```text
C = n/(n-m) * (n/m)**(m/(n-m))
E(r) = C*epsilon*((sigma/r)**n - (sigma/r)**m)
F(r) = C*epsilon/r*(n*(sigma/r)**n - m*(sigma/r)**m)
r_min = sigma*(n/m)**(1/(n-m))
E(r_min) = -epsilon
```

`epsilon` is nonnegative, `sigma` and the cutoff are positive, and
`n > m > 0`. Powers may be nonintegers. The `12,6` case equals ordinary
Lennard-Jones. Zero well depth gives zero interaction even for coincident
centers; active coincident centers are rejected. Nonfinite parameters or
unrepresentable energies/forces fail explicitly.

Directly subtracting the two powers loses precision when `n` approaches
`m`. Native evaluation combines `log1p` and `expm1` with the normalization
before subtraction, preserving the finite logarithmic limit. An 80-digit
independent reference covers powers separated by about `1e-12`, as well
as ordinary, fractional and subunit powers. This numerical rearrangement
is intentional; the pinned source evaluates the two powers separately.

`cutoff_mode` is `"none"` (default), `"energy_shift"`, or `"force_shift"`.
The energy shift subtracts `E(rc)`. The force shift also adds
`(r-rc)*F(rc)` to energy and subtracts `F(rc)` from radial force, so
both vanish continuously. Source `mie/cut` supports the first two
conventions; force shifting is a native extension. `search` chooses
`"auto"`, `"all"`, or `"cell"`. Tail corrections and rRESPA splitting
are not implemented for this model.

## Typed coefficients and import

Mixture rows are
`[type_i,type_j,epsilon,sigma,repulsive,attractive,cutoff]`.
Every type needs a diagonal row. Explicit unlike rows override mixing;
otherwise `mix` selects `geometric`, `arithmetic`, or `sixthpower`.
Sigma, cutoff and both exponents use the source's distance rule.
Geometric and arithmetic modes use `sqrt(epsilon_i*epsilon_j)`;
sixth-power mixing multiplies it by
`2*sigma_i**3*sigma_j**3/(sigma_i**6+sigma_j**6)`.
Only explicit rows are serialized; rebuilding reproduces the mixed table.

`LammpsData.pair_coefficients("mie/cut", cutoff=...)` reads diagonal
`Pair Coeffs` or explicit `PairIJ Coeffs`. Source rows contain epsilon,
sigma, two powers and an optional cutoff. Supply a positive fallback
cutoff if any source rows omit it. In run files with an imported `system`,
use `style="mie_mixture"`, `lammps_coefficients="mie/cut"` and optional
fallback `cutoff`. Coefficients and all mixed behavior are embedded for
checkpoint and staged-protocol continuation.

`RadialMixture` also accepts uniform `Mie` children, including a nested
`{"style":"mie",...}` specification, for explicit mixtures of different
radial laws. Set search and molecular weights on the outer radial table.
The typed Mie model mixes only Mie laws.

Ordinary `special_bonds.lj` weights multiply the complete shifted energy
and force. `PeriodicImages` supports uniform and typed Mie models,
including self-image cell work. Finite image molecular exclusions use
`ImageSpecialBonds`. Point, sphere and ellipsoid dynamics support NVE,
NVT, NPT and Langevin baths with exact continuation.

## Reproducible validation and references

The [benchmark](../benchmarks/mie.py) retains 37 unchanged LAMMPS source
controls, 613 source frames and 60 exact continuations. Diagonal/PairIJ
imports exercise all three mixing rules, unshifted/shifted energies,
molecular weights and NVE/NVT/NPT. A one-particle primitive cell is
compared to 64 explicit source particles. Independent 80-digit energies
and forces agree within `5.72e-16` after scaling by `max(1,abs(reference))`.
Conservative energy drifts decrease fourfold under timestep halving.
[Measurements and portable source decks](../benchmarks/results/mie/README.md).

Consulted manual and source at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[Mie pair law](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_mie.rst),
[`PairMIECut::compute` and `init_one`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_mie_cut.cpp),
and [pair mixing](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair.cpp).
