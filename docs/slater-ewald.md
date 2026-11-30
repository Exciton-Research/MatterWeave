# Slater charges with direct Ewald electrostatics

`SlaterEwald` / `slater_ewald` adds the long-range form of the fixed-charge
Slater pair law. It follows source `coul/slater/long`, with a fused finite
real-space kernel and the point-charge reciprocal, self and background
convention used by source Ewald. It requires a fully periodic cell.

```text
x = r/decay_length
G_slater(r) = (1-(1+x)*exp(-2*x))/r
G_gaussian(r) = erf(alpha*r)/r
U_real = qi*qj/dielectric*(weight*G_slater-G_gaussian), r < cutoff
U_total = U_real + U_reciprocal + U_self + U_background
```

The real force differentiates the full expression, including the
exponential Slater term. The finite overlap is evaluated directly:
`G_slater(0)=1/decay_length`, `G_gaussian(0)=2*alpha/sqrt(pi)`, with
zero radial derivatives. The source manual's displayed Slater energy
places parentheses differently; the native kernel follows the inspected
serial and accelerator source expressions, as described for
[finite Slater pairs](slater-coulomb.md).

Near the origin the two smooth kernels are evaluated by their convergent
series. In their large-distance regime, native evaluates complementary
erfc/exponential tails rather than subtracting two numbers approaching
1/r. This retains small real-space energy and force contributions.

## Parameters and boundary convention

Constructor order is decay_length, cutoff, alpha, kmax, dielectric,
neutralizing_background, search, special_bonds. Defaults are 1, 3.5,
.5, 9, 1, false, auto and none. Decay length and cutoff are lengths,
alpha is an inverse length, kmax is a positive integer reciprocal range,
and dielectric is positive. The native Coulomb conversion constant is one;
no unit conversion is inferred.

Reciprocal sums use the cubic integer range `[-kmax,kmax]^3`, conducting
external boundaries, and one primary-cell self/background contribution.
Net charge requires `neutralizing_background:true`. The uniform background
has energy `-pi*Q^2/(2*alpha^2*V*dielectric)` and includes its complete
volume derivative in the pressure. This is a direct serial reciprocal
sum; FFT and slab variants are outside this feature.

The real Slater correction is truncated at cutoff, matching the source.
Choose cutoff large enough to converge both the Slater and Ewald tails;
converge alpha and kmax with it. A finite real cutoff can leave a small
energy/force discontinuity. No energy/force shift is added. Source
`pair_modify shift` is also ignored. Molecular Coulomb weights multiply
the Slater kernel inside that cutoff, independently of LJ weights. The
source's finite real-space molecular correction is retained; no extra
bare-pair correction is added outside the cutoff.

## Inputs, images and continued runs

Start with the [runnable example](../examples/slater-ewald.json). JSON
`slater_ewald` accepts the constructor fields directly. The model has a
global decay length/cutoff and no per-type fit coefficients. Source
`coul/slater/long` likewise accepts bare `pair_coeff` type selections,
with one global real cutoff, despite the manual's shared examples showing
optional pair cutoffs for both short- and long-range forms.

The ordinary native model uses minimum real-space images. Wrap it in
`PeriodicImages` / `periodic_images` for complete real-space image sums,
including primitive cells and self-image cell work. Reciprocal, self and
background contributions remain primary-cell quantities. Molecular image
weights use `ImageSpecialBonds`; choose those explicit translated bonds
instead of ordinary SpecialBonds on a finite-image wrapper.

Point, sphere and body NVE/NVT/NPT and Langevin integration supports full
cell virial and exact native continuation. Parameters normalize numeric
scalars, including NumPy floating-point values and integer kmax. Both JSON
forms and staged protocols embed all parameters and continue exactly after
the original run file is deleted.

## Source arithmetic and validation

The [benchmark](../benchmarks/slater_ewald.py) and
[archive](../benchmarks/results/slater-ewald/README.md) retain 53 source
cases, 377 frames and 63 exact native continuations. Controls cover three
decay lengths, two dielectrics, NVE/NVT/NPT, fractional/full/zero Coulomb
exclusions with differing LJ weights, ignored source shifting, charged
backgrounds and complete primitive image cells.

The source evaluates erfc with its documented polynomial approximation
and a rounded Gaussian derivative prefactor. Native uses library erfc
and the exact analytic prefactor. Raw maximum energy and force differences
are `1.04e-8` and `4.94e-8`. These are retained alongside independent
predictions from the literal source polynomial; the native forces are
not modified to reproduce that approximation.

Source Ewald includes charged-background energy but omits its volume
contribution from the global virial. The charged primitive case therefore
has raw pressure difference `.00937482629`. The independent pressure
prediction includes `pi*Q^2/(2*alpha^2*V^2*dielectric)` in each source-minus-
native diagonal component. After accounting for the specified source
arithmetic and background derivative, maximum energy, force and pressure
residuals are `8.60e-16`, `1.58e-15` and `8.91e-16`. Raw source thermo,
dumps and every per-frame prediction are retained separately.

At overlapping charges .2 and -.2, source reports infinite energy and
NaN forces. Native gives energy `-.04`, zero forces and zero virial,
agreeing with the independent finite-core result within `6.94e-18`.
That source-limit audit is separate from compared regular configurations;
nonfinite values are strings in valid JSON and unchanged in raw dumps.

There are 145 independent high-precision real-kernel controls, including
finite overlap and very small real tails; maximum relative error is
`1.49e-14`. Tests also reconstruct the total energy/force/virial from
point Ewald plus an independent Slater correction, check primitive lattice
sums and one translated molecular exclusion, and differentiate all
Cartesian coordinates and all nine affine cell changes. Thirty-six native
particle/bath controls all continue exactly. Three NVE refinement series
have energy-drift ratios between `3.99998` and `4.0010`.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[Slater manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul_slater.rst),
[long-range implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_coul_slater_long.cpp),
[Ewald manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst), and
[Ewald implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald.cpp). Numerical comparisons
use the serial base style with Verlet integration. Source files are unchanged.
