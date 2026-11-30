# MDF energy tapers for typed pair forces

`MDFPairs` / `mdf_pairs` implements the Mei-Davenport-Fernando taper for
source `lj/mdf`, `lennard/mdf` and `buck/mdf`. It multiplies the underlying
energy by a quintic switch and differentiates the complete product:

```text
x = (r-inner)/(cutoff-inner)
S = 1,                         r <= inner
S = (1-x)^3*(1+3*x+6*x*x),      inner < r < cutoff
S = 0,                         r >= cutoff
U_mdf = U*S
F_mdf = F*S-U*dS/dr
```

Energy and its first two derivatives join continuously at both boundaries
when inner is strictly below cutoff. Thus the outer energy vanishes
cubically and force quadratically. Native factors the remaining distance
to the outer cutoff directly, retaining small tails when subtracting the
normalized coordinate from one would lose precision. Logarithmic products
combine signed energy/force contributions before conversion to floats.

## Three underlying models

Set `model` to one of:

| Model | Unmodified energy | Pair parameters |
| --- | --- | --- |
| `lj` | `4*epsilon*((sigma/r)^12-(sigma/r)^6)` | epsilon, sigma |
| `lennard` | `A/r^12-B/r^6` | A, B |
| `buck` | `A*exp(-r/rho)-C/r^6` | A, rho, C |

Each coefficient row contains type1, type2, the model parameters, and
optional inner/outer cutoffs. Omitted cutoffs use the constructor's
`inner=1.5` and `cutoff=3`. Coefficients and distances use consistent
native energy/length units; there is no implicit unit conversion.
LJ epsilon is nonnegative and sigma positive. Buckingham rho is positive.
A/B and Buckingham strengths may be signed. Active singular/cusped cores
fail explicitly at overlapping centers; an identically zero pair bypasses
its unused inverse powers.

Native inner cutoffs are nonnegative and may equal the positive outer
cutoff. Zero inner is a native extension of the source's positive global
inner restriction. Equal cutoffs give the unmodified law below the cutoff
and zero above it; there is no taper interval in that limit.

For example, a two-type LJ mixture with pair-specific taper intervals is:

```python
from matterweave import MDFPairs

potential = MDFPairs(
    ((1, 1, .3, .9, 1.5, 3.), (2, 2, .18, 1.08, 1.4, 2.7)),
    model='lj', mix='arithmetic',
)
energy, radial_force = potential.radial(2., first=1, second=2)
```

`radial` returns the tapered pair energy and outward scalar force for the
given types, including zero outside that pair's cutoff. LJ mixes missing
unlike pairs from like coefficients using `mix="geometric"` (default),
`"arithmetic"` or `"sixthpower"`. It mixes sigma and each cutoff as
distances. Sixth-power energy mixing includes its sigma-dependent factor.
Explicit unlike rows take precedence. All present types need their like
LJ coefficients. A/B and Buckingham require an explicit coefficient row
for every evaluated pair and do not infer unlike parameters.

## Inputs, images and continued dynamics

Start with the imported [LJ](../examples/lj-mdf.json),
[A/B](../examples/lennard-mdf.json), or
[Buckingham](../examples/buck-mdf.json) example. JSON `mdf_pairs` accepts
`coefficients`, `model`, `inner`, `cutoff`, `mix`, `search` and
`special_bonds`. To import source coefficients, replace `coefficients`
with `lammps_coefficients:"lj/mdf"`, `"lennard/mdf"` or `"buck/mdf"`.
The source style selects the matching model; a conflicting explicit model
fails. Pair Coeffs and PairIJ Coeffs are supported. Rows omitting both
cutoffs require global inner/cutoff values on the import. Imported rows
and mixed settings are embedded for continuation without their data file.

There is no additional energy shift: both energy and force already vanish
at the cutoff. Source `pair_modify shift` also leaves these laws unchanged.
Molecular weights use the LJ channel, including fractional weights.
`PeriodicImages` / `periodic_images` sums every finite image inside each
pair's cutoff, including self-image cell work; image-specific molecular
weights use `ImageSpecialBonds`. Point, sphere and body integration supports
NVE/NVT/NPT and Langevin, full cell virial and exact native continuation.
Numeric scalar parameters and coefficient rows, including NumPy scalars,
normalize to ordinary Python numbers for calculation and persistence.

## Validation and references

The [benchmark](../benchmarks/mdf_pairs.py) and
[archive](../benchmarks/results/mdf-pairs/README.md) retain 66 matched
LAMMPS cases, 426 frames and 66 exact native continuations. Controls cover
all three laws, signed A/B and Buckingham strengths, pair-specific
cutoffs, the taper interval, geometric/arithmetic/sixth-power LJ mixing,
fractional molecular weights, ignored source energy shifts, NVE/NVT/NPT
and primitive image cells. No source correction is applied. Maximum energy
and force differences are `5.33e-15` and `5.49e-14`.

Sixty-five independent 100-digit energy/derivative controls include both
cutoff boundaries and the last representable interior distance; maximum
relative error is `2.14e-14`. Tests also check Cartesian energy gradients,
all nine affine cell changes, inactive/overlap limits, degenerate taper
intervals, imports and explicit overrides. Thirty-six additional native
particle/bath controls have exact restart. Three NVE refinement series
give energy-drift ratios between `3.9996` and `4.0000`. Both JSON forms and
staged runs continue exactly after original inputs are deleted.

Conventions were checked against the
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_mdf.rst) and the
[LJ](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_mdf.cpp),
[A/B](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lennard_mdf.cpp) and
[Buckingham](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_buck_mdf.cpp) implementations at
LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The native implementation uses analytic serial forces, including with
NumPy integration. Source accelerator implementations and statistical
tail corrections are outside this feature. Source files are unchanged.
