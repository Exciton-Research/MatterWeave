# Relative-resolution Lennard-Jones pairs

`RelResLennardJones` / `relres_lj` and `RelResPairs` / `relres_pairs`
implement source `lj/relres`: fine LJ interactions at short range, a
fine/coarse force bridge, coarse LJ interactions, and a final force ramp
to zero. Energy integrates those forces and joins continuously across
internal boundaries. Parameters use consistent native energy/length units;
no conversion or cluster parameterization is inferred.

```text
r < fine_inner:                fine LJ
fine_inner <= r < fine_outer:  cubic fine/coarse radial force bridge
fine_outer <= r < coarse_inner: coarse LJ
coarse_inner <= r < cutoff:    cubic coarse force ramp to zero
r >= cutoff:                  zero interaction
```

Both LJ laws use `4*epsilon*((sigma/r)^12-(sigma/r)^6)`. The native bridge
uses endpoint-Hermite forces and their integrated work. It evaluates the
remaining distance to the right endpoint directly, retaining small
fine-only tail energies and forces. Internal energy constants join the
regions regardless of the global cutoff shift.

## Parameters and site categories

Uniform constructor/source coefficient order is fine_epsilon,
fine_sigma, coarse_epsilon, coarse_sigma, fine_inner, fine_outer,
coarse_inner, cutoff. Defaults are .3, .9, .2, 1, 1.3, 1.7, 2.2 and 3.
Epsilons are nonnegative. An active LJ sigma is positive; zero sigma is
accepted for an inactive leg. All cutoffs are positive and ordered as
listed. Equal adjacent cutoffs are permitted and remove that interpolation
interval, with the resulting force jumps left explicit.

A hybrid site has fine and coarse strengths. An ordinary fine-only site
has coarse epsilon zero. Source and native shorten such a pair's effective
coarse_inner and cutoff to fine_outer. Its fine force then ramps to zero
there. Coarse-only parameters have fine epsilon zero, giving a constant
energy/zero-force plateau below fine_inner followed by coarse turn-on.
A pair with both strengths zero is inactive. An active fine LJ core fails
at overlap; inactive fine cores retain their finite constant plateau.

Native cutoff modes are `none`, `energy_shift` (default) and `force_shift`.
They apply to the complete joined energy at the effective outer cutoff.
The fine/coarse continuity constants remain active in every mode, as in
source. Fine-only energy is already zero at its effective cutoff, including
with mode none. The usual finite-width outer force ramp has zero endpoint
force; force shifting is an explicit native extension and also handles
sharp outer limits using the force approached from below.

## Typed mixing and source imports

`RelResPairs` rows contain type1, type2, four LJ parameters, and optional
four cutoffs. Omitted cutoffs use its common constructor settings. Missing
unlike rows mix fine and coarse LJ parameters separately, with
`mix="geometric"` (default), `"arithmetic"` or `"sixthpower"`. All four
cutoffs use the same distance rule. Explicit unlike rows take precedence,
and every present type needs its like coefficient.

Mixing preserves the source site categories: hybrid/ordinary pairs mix
only fine interactions, hybrid/coarse-only pairs mix only coarse ones,
and ordinary/coarse-only pairs are inactive. Zero-strength mixed legs can
retain zero sigma. The source stores a zero cutoff for some wholly inactive
mixed pairs; native keeps valid positive cutoff metadata while their
energy and force remain exactly zero.

```python
from matterweave import RelResPairs

potential = RelResPairs((
    (1, 1, .3, .9, .2, 1.),
    (2, 2, .2, .8, 0., 0.),
    (3, 3, 0., 0., .15, 1.1),
))
energy, radial_force = potential.radial(1.5, first=1, second=2)
```

The typed `radial` method returns the evaluated pair energy and scalar
force, including its cutoff shift and zero outside its effective cutoff.
The uniform model also works as a child of `RadialMixture`.

Start with the [runnable source-import example](../examples/relres.json).
JSON `relres_pairs` accepts `lammps_coefficients:"lj/relres"` instead of
explicit `coefficients`. Pair Coeffs and PairIJ Coeffs support either four
LJ values or four values plus all four cutoffs. Rows omitting cutoffs require
all four global cutoff settings on the import. The standalone data API is
`data.relres_coefficients(fine_inner, fine_outer, coarse_inner, cutoff)`.
Imported rows embed their effective cutoff geometry for continued runs.

Molecular weights use the LJ channel, including fractional weights.
`PeriodicImages` adds complete finite pair images and self-image cell work;
translated molecular weights use `ImageSpecialBonds`. Point/sphere/body
NVE/NVT/NPT and Langevin support full cell virial and exact native
continuation. Parameters and coefficient rows normalize NumPy scalars for
calculation and persistence. Both JSON forms and staged runs continue after
the original data/run files are deleted.

## Source slope convention

The source manual describes a bridge with continuous force and force
slope. The inspected source coarse turn-on polynomial instead joins
**the negative coarse LJ force slope** at fine_outer. Native retains that
literal force convention and integrates it conservatively. Force is
continuous for a nonzero bridge width, while its derivative generally
jumps at the coarse boundary. The final outer ramp uses the ordinary
coarse force slope and has the expected smooth zero-force endpoint.

A separate source audit at fine_outer=1.7 measures left force slope
`-.40754501` and right slope `.40754827` with spacing 1e-6. The analytic
coarse LJ slope is `.40754910`. Native gives the same measured left
slope as source. Both OPENMP and KOKKOS inherit the base coefficient
initialization, including this convention. Source files are unchanged.

## Validation and references

The [benchmark](../benchmarks/relres.py) and
[archive](../benchmarks/results/relres/README.md) retain 88 matched source
cases, 592 frames and 78 exact native continuations. Controls cover hybrid,
fine-only and coarse-only laws, sharp internal/outer limits, all three
mixing rules with three site categories, shifted/unshifted energies,
fractional molecular weights, NVE/NVT/NPT and primitive image cells.
No source correction is applied. Maximum energy and force differences
are `3.50e-15` and `3.56e-14`.

There are 151 independent 110-digit source-polynomial controls, including
all three native cutoff modes and a relative fine-only tail check;
maximum reported scaled error is `2.23e-16`. Tests differentiate Cartesian
coordinates and all nine cell changes, compare the fine-only limit with
an independently exposed smooth LJ law, verify imported mixing/overrides,
and exercise NumPy parameters and exact continued protocols. Thirty-six
additional native particle/bath/mode controls all continue exactly. Three
NVE refinement series have drift ratios `3.99998` to `4.0000`.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_relres.rst) and
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_relres.cpp).
Numerical comparisons use the serial base style with Verlet integration.
Source accelerator kernels and cluster parameter fitting are outside this
native pair feature.
