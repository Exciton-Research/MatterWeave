# Distance-dependent dielectric correction

`DielectricCorrection` / `dielectric_correction` adds the implicit-solvent
charge correction of source `coul/diel`. Distances use consistent native
length units; charges use the same convention as `Coulomb` and `Ewald`.
The native Coulomb conversion constant is one. Energy, force and full
cell virial follow the same conservative energy:

```text
z = (r-center)/width
permittivity(r) = (5.2+bulk)/2 + (bulk-5.2)/2*tanh(z)
U = qi*qj/(dielectric*r)*(bulk/permittivity(r)-1), r < cutoff
U = 0,                                              r >= cutoff
```

Constructor order is bulk, center, width, cutoff, dielectric. Defaults are
78, 1.375, .112, 3.5 and 1. Bulk, width, dielectric and cutoff must be
positive; center may be any finite length. `potential.permittivity(r)`
returns the profile. Its contact-side asymptote is 5.2 and its large-distance
asymptote is bulk. At a finite distance, including zero, its value still
follows the profile; setting a positive center does not impose an exact
5.2 boundary value at zero.

## Coulomb composition and charge scaling

This term corrects a separately supplied Coulomb interaction. `bulk`
controls the profile and `dielectric` controls its overall charge scale.
They are distinct inputs, matching the source pair coefficient and global
`dielectric` command. Neither sets the other automatically. For full
short-range energy `qi*qj/(permittivity(r)*r)` set both terms' dielectric
to the desired bulk value:

```python
from matterweave import Coulomb, DielectricCorrection

potentials = (
    Coulomb(cutoff=3.5, dielectric=78.),
    DielectricCorrection(bulk=78., dielectric=78.),
)
```

Both terms apply their own cutoffs. Compose with `Ewald` or a mesh charge
model for long-range point electrostatics instead of truncated `Coulomb`.
A neutralizing background or reciprocal-space term belongs to that base
charge model; this finite correction adds neither. Gaussian cores and
other radial interactions can be added independently.

The implementation evaluates an equivalent logistic ratio in logarithms:

```text
bulk/permittivity(r)-1 = (bulk-5.2)/(5.2+bulk*exp(2*z))
```

This retains small tails after direct tanh subtraction would round to
zero. It also combines charge magnitudes before exponentiation, retaining
representable results when a direct charge product underflows or
overflows. Zero charge bypasses unused geometry. Bulk equal to 5.2 gives
an identically zero correction. Other active corrections require positive
separation and fail at an overlapping pair.

## Typed inputs, images and continuation

The [runnable example](../examples/dielectric-correction.json) imports
`PairIJ Coeffs # coul/diel` from a local source data file and composes the
correction with `Coulomb`. Use `lammps_coefficients:"coul/diel"` and
`dielectric:78` on `RadialMixture` / `radial_mixture`. A source coefficient
row contains bulk, center and width, followed by an optional cutoff. The
source accepts that optional cutoff although the inspected manual lists
only the global cutoff. Complete explicit pair coefficients are required;
there is no inferred mixing. Plain `Pair Coeffs` also works when it covers
all active pairs.

Standalone and typed models use the Coulomb channel of `SpecialBonds`,
including fractional weights. `PeriodicImages` / `periodic_images` adds
complete finite real-space images, self-image cell work and image-specific
molecular weights. Native modes `none`, `energy_shift` and `force_shift`
use the actual particle charges in their cutoff corrections. Native shifts
are explicit extensions: the pinned source ignores `pair_modify shift`
for this law, as documented for its 13 Nov 2026 change.

All parameters normalize scalar numeric inputs to ordinary Python numbers.
Point, sphere and body integration supports NVE, NVT, NPT and Langevin
with exact native continuation. Checkpoints embed imported coefficients;
continued protocols work after the original data/run files are deleted.

## Source differences and validation

The source keeps bulk permittivity as one scalar: the last `pair_coeff`
assignment changes the value used for every type pair. Its center, width
and cutoff remain pair-specific. Native typed mixtures honor each pair's
bulk value. Matched controls use a common bulk; a separate three-bulk
audit reconstructs the actual source behavior independently. The source
matches that reconstruction within `6.94e-18`; its largest energy/force
difference from the native per-pair interpretation is `.00981582`.

A separate far-tail audit at r=3.5 has source energy zero and force
`-1.39431e-19`. Native energy `-4.52908e-21` and force `-8.21704e-20`
agree with 100-digit calculus within `1.03e-14` relatively. Both raw source
decks/dumps are retained and are separate from matched controls.

The [benchmark](../benchmarks/dielectric_correction.py) and
[archive](../benchmarks/results/dielectric-correction/README.md) retain 75
matched source cases, 507 frames and 108 exact continuations. They cover
bulk above/below 5.2, the identically zero model, two charge scales,
pair-specific profile shapes/cutoffs, full Coulomb composition, molecular
weights, NVE/NVT/NPT and primitive image cells. No source correction is
applied. Maximum energy and force differences are `3.65e-15` and
`3.02e-14`. Forty-two independent 100-digit controls, including extreme
charge products, have maximum relative error `1.93e-13`. There are 72
native point/sphere/body controls across four baths, three cutoff modes
and Coulomb composition. Six NVE refinement series give energy-drift
ratios `4.00000` to `4.00004`. Tests check Cartesian gradients and all nine
affine cell changes, typed imports, both JSON forms and exact persistence.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul_diel.rst) and
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_coul_diel.cpp).
Matching OPENMP, KOKKOS and GPU expressions were inspected; numerical
comparisons use the serial base style. Source files are unchanged.
