# Angular distribution functions

`angular_distribution` measures one or more neighbor-angle histograms
without a force field or NumPy. It reports probability density, cumulative
angles per center and exact integer counts, with typed radial shells and
complete periodic images.

```python
from matterweave import angular_distribution

all_angles = angular_distribution(state, 2.8, bins=37)
typed = angular_distribution(state, bins=37, ordinate="cosine", triples=(
    (1, 2, 3, 0.2, 2.4, 0.4, 2.8),
    (1, "1*2", "2*3", 0.0, 2.0, 0.5, 2.8),
))
print(all_angles.rows)
print(typed.counts, typed.center_counts)
```

The [example](../examples/angular_distribution.py) measures a right
triangle or a native JSON state:

```sh
python3 examples/angular_distribution.py --out angles.json
python3 examples/angular_distribution.py --input examples/snap.json \
  --cutoff 2.8 --bins 37 --ordinate cosine
```

## Triples, shells and groups

Supplying cutoff requests one histogram with all center and neighbor
types and both shells [0,cutoff]. Alternatively supply `triples`, with
each row containing
`(I_types,J_types,K_types,J_inner,J_outer,K_inner,K_outer)`.
These explicit shell definitions replace cutoff; do not supply both.
Types accept an integer, explicit type collection, None for all present
types, or source-style wildcards such as `1*2`, `*2`, `2*` and `*`.
Unoccupied type selections give zero counts.

A matching center I and two distinct physical neighbors J and K define
an angle. Both center-neighbor lengths must lie in their specified shells.
Shell bounds are inclusive, following the source implementation; its
manual instead writes strict inequalities. Inner radii are nonnegative
and outer radii must be larger and finite. Overlapping J/K type selections
or shells do not double-count an unordered neighbor pair. Swapping the
J and K definitions leaves its histogram unchanged.

`ids` selects the whole analysis group: I, J and K must all belong to it.
This differs from analyses that restrict only centers. Center counts
include every selected particle with a matching I type, including centers
that cannot form an angle. A given angle can contribute to several
separately requested histograms.

## Bin and normalization conventions

Default bins=36 and ordinate="degree" give uniform bins in [0,180).
The other ordinates are "radian" in [0,pi) and "cosine" in [-1,1).
The upper endpoint is excluded, matching source ADF: exactly antiparallel
bonds are omitted in degree/radian output; exactly parallel bonds are
omitted in cosine output. The lower endpoint is included. Internal
boundaries belong to the higher bin.

For each histogram, the probability density in a bin is its accepted
count divided by total accepted angles and bin width. Its integral in the
chosen ordinate is one when any angle is accepted, otherwise zero.
Cumulative values are the counts through each bin divided by the matching
center population. Their final value is the accepted number of angles per
matching center. Degree/radian cumulative values increase with angle;
cosine cumulative values increase with cosine, from antiparallel toward
parallel directions. A row's coordinate is the bin midpoint, while its
cumulative count includes the entire bin.

`AngularDistribution` contains coordinates, probabilities, coordination
(the cumulative angles per center), counts, center_counts, resolved
type_sets, shells and ordinate. The count, probability and cumulative
arrays have one row per bin and one column per requested histogram.
`rows` interleaves coordinate, PDF1, cumulative1, PDF2, cumulative2, ...
in source array order. Counts and cumulative populations are dimensionless;
PDF values have inverse units of the selected ordinate.

## Geometry, exclusions and limits

Native normalizes vectors with hypot and uses atan2 of their cross-product
norm and dot product for degree/radian angles. This retains angular
resolution near collinearity. Cosine output uses the normalized dot
product directly, bounded to [-1,1]. Uniform length changes from 1e-200
to 1e200 preserve histogram counts in the open-system checks.

An accepted angle involving an overlapping center-neighbor pair is
undefined and raises an error. Unused overlaps do not evaluate an angle.
Choose a positive inner shell radius to exclude such neighbors.

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
[snapshot structure analysis](structure.md). Inclusive shells require an
outer radius strictly smaller than half the shortest periodic face height
in the default nearest-image mode. Use images=True for complete image
neighborhoods. Distinct physical copies retain their own directions, even
when their owner IDs coincide. Primitive-cell histograms then reproduce
supercell populations.

Center-neighbor pairs excluded in both LJ and Coulomb channels are omitted;
any nonzero factor retains the whole neighbor. The J-K pair need not itself
be included in the neighbor graph. Complete-image molecular exclusions
require ImageSpecialBonds.

Default limits are max_images=100000, max_pairs=1000000,
max_terms=1000000 and max_values=1000000. The work limit counts candidate
unordered neighbor-pair comparisons across centers and histograms. The
output limit bounds bins times requested histograms. Invalid groups,
shells, ordinates and resource settings fail clearly.

## Source endpoint differences and validation

Source degree/radian ADF uses acos of a dot product formed from squared
lengths. Near an antiparallel endpoint, its rounding can include or exclude
an angle differently from native atan2 geometry. Since the upper endpoint
is omitted and the PDF normalizes accepted counts, this can alter both
the last bin and the probability density elsewhere. Exact bin-boundary
and shell-boundary inputs can likewise change classification under
coordinate roundoff. The archive retains separate perfect-crystal endpoint
audits; their source counts reconstructed from cumulative values differ
only in the last bin. Matched lattice controls use cosine coordinates,
whose antiparallel endpoint is included.

Conventions were checked against the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_adf.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_adf.cpp).
The [benchmark](../benchmarks/angular_distribution.py) stores raw input
decks, atomic data, source histogram files, native counts and
[results](../benchmarks/results/angular-distribution/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.angular_distribution --lmp /path/to/lmp \
  --out benchmarks/results/angular-distribution
```

Controls cover all ordinates, overlapping typed shells, molecular factors,
groups, skew cells, primitive crystal images, inclusive radii and angular
endpoints. Independent checks use right-triangle multiplicities and angles
from the law of cosines, plus extreme length-unit changes. Continued
point, sphere and body trajectories in NVE, NVT, NPT and Langevin retain
every histogram and metadata field exactly after checkpoint restart.
