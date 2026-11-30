# Standalone molecular Coulomb corrections

`CoulombExclusions` / `coulomb_exclusions` adds the bare molecular charge
correction used by source `coul/exclude`, exposed as a complete explicit
pair sum for composition with a solver that returns full Coulomb energy:

```text
U_correction = sum((weight-1)*qi*qj/(dielectric*r))
```

Only selected molecular pairs contribute. Nonmolecular pairs and pairs
with weight one contribute zero. Weights use the Coulomb channel of
`SpecialBonds`, independently of LJ weights. Ordinary molecular pairs
use their nearest physical separation. Native evaluates every selected
pair without a distance cutoff; the source's finite neighbor-list reach
is recorded separately below.

Constructor order is dielectric, special_bonds, with defaults 1 and none.
Dielectric is positive. Native charge units use the same unit Coulomb
conversion constant as the other charge models; no conversion is inferred.
With no selected pairs, the correction is zero. Zero charges and zero
correction weights bypass unused geometry. An active bare correction
fails at overlap. Logarithmic charge/distance products and a robust vector
norm retain representable results even when an unscaled charge product
or squared distance underflows.

## Compose with a full charge solver

```python
from matterweave import Ewald, CoulombExclusions, SpecialBonds

weights = SpecialBonds(((0, 1), (1, 2), (2, 3)),
                      lj=(0., 0., 0.), coul=(.2, .4, .6))
potentials = (
    Ewald(cutoff=3.5, alpha=.5, kmax=7, dielectric=2.),
    CoulombExclusions(dielectric=2., special_bonds=weights),
)
```

Assign molecular weights to the correction only in this composition;
keep the base solver's special_bonds unset. Its full charge energy plus
this term equals the corresponding point Ewald energy with molecular
exclusions, including pairs beyond the real-space cutoff. Native point
Ewald can also apply its own exclusions directly. This standalone term
supports compositions in which the full charge solver is kept separate.

Start with the [runnable composed example](../examples/coulomb-exclusions.json).
JSON `coulomb_exclusions` accepts dielectric and a special_bonds object.
For a correction-only run, top-level special_bonds can attach its topology
as usual. In a composition, put the weights inside the correction entry
so they are applied once. No source pair coefficients are fitted or
imported; the inputs are charges, topology and molecular weights.

## Translated pairs and continued dynamics

Wrap the correction in `PeriodicImages` with `image_special_bonds` to
select explicit translated molecular pairs. This evaluates the selected
physical corrections once; it does not replicate every excluded pair
over all lattice images. A translated bond still generates its 1-2,
1-3 and 1-4 topology, following `ImageSpecialBonds`. Canonical self images
add cell work and no net center force. Keep molecular image weights on
the correction wrapper when composing with a full periodic charge sum.

All Cartesian forces and the complete cell virial differentiate the
reported energy. Point/sphere/body NVE/NVT/NPT and Langevin support exact
native continuation. Dielectric inputs normalize numeric scalars for
calculation and serialization. Both JSON forms and staged runs embed
topology and weights and continue after the original run file is deleted.

## Source neighbor reach and numerical limits

The inspected source compute loop uses the finite neighbor list and does
not test the nominal pair cutoff again. With cutoff 3.5 and neighbor skin
.3, it includes an excluded pair at r=3.65 but omits one at r=3.85.
Native evaluates both explicit corrections, matching the intended full
molecular subtraction independently of neighbor reach. Separate audits
retain source energy/force `.0109589041096` / `.00300243948208` at r=3.65,
and source zero / zero at r=3.85. Native at r=3.85 gives
`.0103896103896` / `.00269860010120`, agreeing with the complete analytic
correction. The OPENMP compute loop uses the same neighbor-list convention.

A separate tiny-pair audit has charges of magnitude 1e-200 and separation
1e-200. Source energy/force are NaN after squared-distance and charge-product
underflow. Native retains energy `9.99999999999978e-201` and force 1.
Nonfinite source values are strings in valid JSON; raw dumps are unchanged.
Source files are not modified.

## Validation and references

The [benchmark](../benchmarks/coulomb_exclusions.py) and
[archive](../benchmarks/results/coulomb-exclusions/README.md) retain 64
matched cases, 712 source frames and 78 exact native continuations.
Matched controls keep selected pairs inside source neighbor reach and
cover three dielectrics, full/fractional/no correction, two LJ weight
choices, like/unlike charges and NVE/NVT/NPT. No source correction is
applied. Maximum energy and force differences are `9.72e-17` and
`6.67e-16`.

There are 122 independent 100-digit bare-pair controls, including zero
weights/charges and extreme products; maximum relative error is
`7.22e-14`. Tests check Cartesian gradients, all nine affine cell changes,
translated self-image work and equivalence to Ewald's built-in molecular
correction with a shorter real-space cutoff. Twenty-four additional native
particle/bath controls cover the standalone correction and its composition
with point Ewald, all with exact continuation. Two NVE refinement series
have energy-drift ratios `3.99995` to `4.00001`. Both JSON forms and deleted-
input staged continuation are covered.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[Coulomb manual, coul/exclude section](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst),
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_coul_exclude.cpp), and
[OPENMP implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_coul_exclude_omp.cpp).
Numerical comparisons use the serial base style with Verlet integration.
Source distributed/accelerated kernels are outside this native correction.
