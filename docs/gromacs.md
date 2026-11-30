# GROMACS-style LJ and Coulomb switching

`GromacsLennardJones` / `gromacs_lj` and `GromacsCoulomb` /
`gromacs_coulomb` add the conservative additive force switches used by
source `lj/gromacs` and `lj/gromacs/coul/gromacs`. Compose their terms for
the combined force field. Parameters use consistent native energy, length
and charge units; the Coulomb conversion constant is one.

## Additive energy and force correction

For each inverse-power energy term U(r), let h=cutoff-inner and evaluate
Uc, Fc and the radial force slope Dc at the outer cutoff. The correction is:

```text
A = (3*Fc-h*Dc)/h^2
B = (-2*Fc+h*Dc)/h^3
C = -Uc-h*Fc/2+h^2*Dc/12

U_switched = U(r)+C,                         r <= inner
U_switched = U(r)+C+A*(r-inner)^3/3
                         +B*(r-inner)^4/4,   inner < r < cutoff
U_switched = 0,                              r >= cutoff
```

Force differentiates the full expression. The energy and first two
derivatives join at both finite-width boundaries. The correction is
applied to LJ's inverse twelfth and sixth powers and to Coulomb's inverse
first power. Energy and force vanish cubically and quadratically at the
outer cutoff. This additive switch has different coefficients from an
energy multiplied by an MDF taper or a Hermite continuation of the
entire LJ force.

Native computes positive inverse-power remainders and factored cutoff
distances before combining the signed LJ terms. It preserves small tails
instead of cancelling complete core and correction values. Coefficients
and charge magnitudes combine in logarithms before exponentiation,
retaining representable results when unscaled powers or charge products
underflow or overflow.

## Parameters and composition

LJ constructor order is epsilon, sigma, inner, cutoff, with defaults
.3, .9, 1.6 and 3. Epsilon is nonnegative; sigma is positive for an active
LJ term and may be zero when epsilon is zero. Inner is positive and must
not exceed cutoff. Coulomb constructor order is inner, cutoff, dielectric,
with defaults 1.2, 3.4 and 1. Coulomb inner may be zero; dielectric and
cutoff are positive. Active inverse-power cores fail at overlapping
centers. Zero epsilon or zero charges bypass unused geometry.

```python
from matterweave import GromacsLennardJones, GromacsCoulomb

potentials = (
    GromacsLennardJones(epsilon=.3, sigma=.9, inner=1.6, cutoff=3.),
    GromacsCoulomb(inner=1.2, cutoff=3.4, dielectric=2.),
)
```

LJ and Coulomb may have different switching intervals. These are
finite-range charge interactions; there is no reciprocal-space, self or
background term. Source global `dielectric` corresponds to the native
Coulomb dielectric. Molecular LJ and Coulomb weights apply separately.

Native supports equal inner/outer cutoffs as the sharp energy-shifted
inverse-power limit. The source accepts those settings but its coefficient
calculation divides by the zero width; a separate source audit records
its resulting undefined energy. The sharp limit has a force jump at
cutoff. Native `cutoff_mode="force_shift"` adds the corresponding linear
energy correction and evaluates its small quadratic tail directly.

For ordinary nonzero switching widths, native cutoff modes none,
energy_shift and force_shift give the same already-zero outer energy and
force. Source `pair_modify shift` likewise has no effect on these laws.

## Typed inputs and source coefficients

Start with the [LJ example](../examples/gromacs-lj.json) or
[combined example](../examples/gromacs-combined.json). Both models work
standalone or as explicit children of `RadialMixture`. Python callers can
build an LJ table using `GromacsLennardJones.mixture` with rows
`(type1,type2,epsilon,sigma[,inner,cutoff])`. Missing cutoffs use its inner
and cutoff settings. Missing unlike rows mix from like coefficients with
geometric (default), arithmetic or sixth-power mixing; both cutoff
boundaries mix as distances. Explicit unlike rows take precedence, and
all present types need their like coefficient.

For source coefficient import, put `lammps_coefficients:"lj/gromacs"`
on a JSON `radial_mixture`. Supply global inner/cutoff settings when
coefficient rows omit their two cutoffs. `mixing` selects the source mix
rule. Both Pair Coeffs and PairIJ Coeffs are supported.

Import of `"lj/gromacs/coul/gromacs"` reads its **LJ coefficients**.
That source style permits only epsilon/sigma rows, with global inner/outer
cutoffs. Add a separate `gromacs_coulomb` entry for its charge term,
using the desired Coulomb interval and dielectric as in the combined
example. A coefficient row with extra per-pair cutoffs is rejected for
that combined source style.

`PeriodicImages` / `periodic_images` adds complete finite pair images and
self-image cell work; translated molecular weights use `ImageSpecialBonds`.
Point/sphere/body NVE/NVT/NPT and Langevin support full cell virial and
exact native continuation. Numeric scalar inputs and completed mixed
coefficients serialize as ordinary Python numbers. Both JSON forms and
staged protocols continue after original data/run files are deleted.

## Validation and source limits

The [benchmark](../benchmarks/gromacs.py) and
[archive](../benchmarks/results/gromacs/README.md) retain 60 matched
source cases, 636 frames and 84 exact native continuations. Controls cover
standalone LJ and combined LJ/Coulomb laws, heterogeneous typed parameters,
three mixing rules, two dielectrics, zero/nonzero Coulomb onset, distinct
LJ/Coulomb cutoffs, different molecular weight channels, NVE/NVT/NPT,
ignored source shifting and primitive image cells. No source correction
is applied. Maximum energy and force differences are `1.07e-14` and
`4.50e-14`.

There are 65 independent 120-digit energy/derivative controls, including
thin switching intervals, sharp limits, the last representable interior
distance and extreme charge products. Maximum scaled error is `9.81e-15`;
maximum reported relative error is `9.01e-14`. Tests check Cartesian
forces, all nine affine cell changes, mixing/imports/overrides, inactive
limits, NumPy parameters and exact continued protocols. Thirty-six
additional native particle/bath controls all continue exactly. Three NVE
refinement series have energy-drift ratios `3.99979` to `4.00001`.

In the zero-width source audit, source energy is NaN but force remains
finite. Native gives energy `-.251118440578` and force `-.785474715618`,
agreeing with independent calculus within `8.89e-16` relatively. At the
last interior Coulomb cutoff float, source energy/force are
`2.60209e-18` and `2.04085e-18`; native retains the analytic negative
values `-1.42848e-49` and `-9.64996e-34`, agreeing with independent
calculus within `2.09e-14` relatively. Audit decks and raw dumps are
separate from matched controls; nonfinite values are strings in valid JSON.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_gromacs.rst),
[LJ implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_gromacs.cpp), and
[combined implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_gromacs_coul_gromacs.cpp).
Matching OPENMP, KOKKOS and GPU expressions and inherited coefficient
initialization were inspected. Numerical comparisons use serial base
styles with Verlet integration. Source files are unchanged.
