# Snapshot coordination, centrosymmetry and radial distributions

`coordination_numbers`, `centrosymmetry` and `radial_distribution` analyze
native `State` snapshots. They use the current geometry and particle types,
require no potential, and work without NumPy. Input data and dump readers
can supply the same states. These functions do not change the snapshot.

```python
from matterweave import coordination_numbers, centrosymmetry, radial_distribution

counts = coordination_numbers(state, 2.8, type_sets=(None, 1, (2, 3)))
cs = centrosymmetry(state, 2.8, neighbors=4, axes=True)
rdf = radial_distribution(state, 2.8, bins=100,
                          type_pairs=((None, None), (1, 2), (2, 1)))
print(rdf.rows)  # r, g_all, coordination_all, g_12, coordination_12, ...
```

The [executable example](../examples/structure.py) analyzes a perfect FCC
crystal by default, or a JSON run input supplied with `--input`. It writes
JSON containing particle IDs, coordination, centrosymmetry, RDF rows and
raw histogram counts. Run from the repository or an installed package:

```sh
python3 examples/structure.py --out structure.json
python3 examples/structure.py --input examples/nm.json --cutoff 2.8 \
  --neighbors 4 --out structure-cluster.json
```

## Coordination counts and selections

Each neighbor strictly inside cutoff contributes one. Duplicate positions
are valid distinct particles. `type_sets=None` counts all types. Otherwise,
supply one selection per output column. A selection is None, one positive
integer, an explicit sequence of positive types, or a numeric wildcard
such as `"*"`, `"*3"`, `"2*"` or `"2*4"`. One column returns a tuple of
integers; multiple columns return one tuple per primary particle.

`ids` restricts central particle IDs; other output rows are zero.
`neighbor_ids` independently restricts neighbors. Both default to all
particles. Explicit groups may be empty and must contain distinct known
IDs. Neighbor types absent from the state give zero counts.

## Centrosymmetry and local axes

`neighbors` is a positive even integer, `"fcc"` (12) or `"bcc"` (8).
For each center, take its N nearest neighbors within cutoff, compute all
N*(N-1)/2 squared vector sums, and add the smallest N/2:

```text
CS = sum of N/2 smallest |R_j+R_k|^2, j < k
```

Selected pairs may share a neighbor. This follows the source definition;
it does not impose a disjoint pairing. Insufficient neighborhoods and
centers outside `ids` return zero. CS has dimensions of length squared,
as the source's unnormalized formula does. Uniformly displaced centers
in a perfect centrosymmetric shell give CS=2*N*|displacement|^2 while
neighbor selection is unchanged.

With axes=True, each row contains CS followed by three unit vectors.
The first two join the neighbor pairs with the two smallest sum squares.
The third is their normalized cross product. Degenerate directions or
missing neighborhoods give zero vectors. Signs are conventional. Native
uses distance, particle ID and image displacement to resolve numeric
ties. If N cuts through a degenerate shell, different equally near
neighbor choices can give different CS values; choose N to include the
complete shell for comparisons. Crystal axes are likewise nonunique
when several pair sums tie.

## RDF counts and density normalization

Uniform bins cover [0,cutoff); radii are bin centers. A distance exactly
on cutoff is excluded. Each physical pair contributes to both allowed
central/neighbor orientations, so raw counts are ordered. Histograms may
overlap and central/neighbor type selections need not be disjoint.
Both particles must belong to `ids`.

For populations Ni, Nj and D particles belonging to both selections:

```text
ideal_pairs = Ni*Nj-D
g_bin = ordered_count * cell_measure / (shell_measure * ideal_pairs)
coordination_bin = cumulative_ordered_count / Ni
```

The measure is the full cell volume in 3D and xy area in 2D. Shells have
volume 4*pi*(r_upper^3-r_lower^3)/3 or area
pi*(r_upper^2-r_lower^2). Factored shell differences avoid subtracting
nearby powers. Native recomputes populations on every call, including
changed groups or types. Partial RDFs distinguish the central species:
g_12=g_21, but their cumulative coordination can differ when populations
differ.

`RadialDistribution` exposes `radii`, `values`, `coordination`, `counts`,
normalized `type_pairs`, `center_counts`, `neighbor_counts` and
`overlap_counts`. Bin-valued fields contain rows, one column per
histogram. `rows` interleaves g and coordination in source output order.
Zero ideal populations produce zero g and coordination, matching the
source convention; raw counts remain available. In particular, a
one-particle primitive cell can have self-image counts but zero normalized
RDF under this finite-population convention.

A cell is required for normalization. Dimension 2 requires flat xy
positions, no xz/yz tilt and no z periodicity in the native state. LAMMPS
requires a periodic z boundary in a 2D input but suppresses that direction
through its separate dimension setting; native represents the suppressed
direction explicitly as nonperiodic. For nonuniform or partially periodic
samples the global cell density has the same interpretation limits as
the source RDF; raw counts and coordination remain available.

## Images, molecular topology and limits

All functions default to nearest-image distances and enforce the normal
half-cell cutoff rule. `images=True` includes every lattice copy inside
cutoff, including both directions of self images. Tilted and partially
periodic cells are supported. This gives full coordination environments
in primitive cells without requiring a supercell.

`special_bonds=SpecialBonds(...)` applies ordinary molecular exclusions.
Complete images instead require `ImageSpecialBonds`, preserving the
translation of every bond. A pair is excluded when both its LJ and
Coulomb factors are zero. Any nonzero factor retains a whole neighbor;
fractional interaction weights do not multiply counts. With no supplied
topology all neighbors are included. Source coordination/centrosymmetry
inherit the active pair style's neighbor list, so long-range force styles
can retain excluded pairs differently. The archived exclusion controls
use pair_style zero with matching topology.

`search` selects auto, all or cell. `max_images` defaults to 100000
candidate copies per pair; `max_pairs` bounds accepted half pairs at
1000000. Centrosymmetry's `max_terms` bounds neighbor combinations at
1000000. RDF's `max_values` bounds bins times histogram count at 1000000.
Invalid groups, selectors, cutoffs and resource settings fail clearly.
Extreme ordinary cutoffs use direct Cartesian norms when squared
cutoffs underflow or overflow. Periodic image enumeration and RDF shell
fractions require representable finite intermediate geometry.

## Source references and audited differences

References are the manuals for [coordination](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_coord_atom.rst),
[centrosymmetry](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_centro_atom.rst) and
[RDF](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_rdf.rst), and the corresponding
[coordination source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_coord_atom.cpp),
[centrosymmetry source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_centro_atom.cpp) and
[RDF source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_rdf.cpp). OPENMP versions and the available
KOKKOS coordination/centrosymmetry implementations were inspected.

Two separate audits retain behavior outside the matched controls:

* Source 2D RDF internally reverses a single-type request when its central
  type number exceeds its neighbor type, but its 2D cumulative normalization
  does not restore the original orientation. With unequal populations,
  the resulting coordination is multiplied by Ni/Nj. Native uses the
  requested central population. The source g values remain symmetric and
  match native. The OPENMP implementation has the same 2D branch.
* Source centrosymmetry initializes its search for the two best axis
  pairs with the cutoff squared. Pair-sum squares can exceed that bound
  even though both neighbors are inside cutoff. Such directions are
  never assigned, leaving missing or stale axes. Native selects the
  actual two smallest pair sums, then safely normalizes them. Scalar CS
  still matches. Base, OPENMP and KOKKOS share the restrictive initial
  bound. The audit records the unassigned directions and raw output;
  their uninitialized values are not used as correctness targets.

No parent source was changed. For bin-edge and degenerate-shell controls,
small floating-point changes to distances can affect inclusion or ties;
matched controls avoid ambiguous shell truncation.

## Reproducible validation

The [archive](../benchmarks/results/structure/README.md) records matched
2D/3D, orthogonal/triclinic, typed/grouped and molecular controls; perfect
and displaced FCC/BCC crystals; primitive self/mixed image environments;
and both separate source audits. Independent Cartesian lattice enumeration
checks counts and histogram bins, an 80-digit pair-sum calculation checks
CS, and closed-form shell volumes and displaced-center formulas check
normalization and defects. Exact continuation checks recompute all three
observables after restarting point, spherical and aspherical trajectories
in NVE/NVT/NPT/Langevin ensembles.

Across the 44 matched controls, coordination counts agree exactly; maximum
CS/axis-projector error is 5.33e-15. Maximum RDF absolute and scaled errors
are 7.11e-14 and 8.54e-16. The reversed-type 2D audit has a raw cumulative
coordination error of one and a predicted-source residual of 1.43e-14
across its full RDF rows. The axis audit identifies twelve unassigned
direction slots across its two source frames.
