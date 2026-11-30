# Clusters, bond fragments and aggregates

`cluster_ids`, `fragment_ids` and `aggregate_ids` label connected
components of a native snapshot. Labels are the smallest particle ID in
each component. Calculations use exact Python integers and work without
NumPy. Spatial components and explicit bond topology are separate inputs.

```python
from matterweave import cluster_ids, fragment_ids, aggregate_ids

bonds = ((41, 83), (97, 131))
clusters = cluster_ids(state, .8)
fragments = fragment_ids(state, bonds)
aggregates = aggregate_ids(state, .8, bonds)
```

The [executable example](../examples/connectivity.py) writes all three
label sets and both fragment-singleton conventions as JSON:

```sh
python3 examples/connectivity.py --out connectivity.json
```

Supply `--input` for native JSON coordinates and `--bonds` for a JSON
array of active two-ID bond rows. With an input and no bond file, its
explicit bond graph is empty. These are snapshot analyses; they do not
run the supplied simulation or infer bonds from its force field.

## Component definitions

A cluster joins selected particles whose separation is strictly smaller
than cutoff, then takes the transitive closure of those links. A chain
can connect particles farther apart than cutoff. An isolated selected
particle forms its own cluster.

A fragment joins selected particles using the supplied active bond edges.
Distance and force-field parameters do not affect these links. The
`single` option defaults to False: a particle with no bonds anywhere in
the supplied topology has no fragment label. With single=True it forms
a one-particle fragment.

An aggregate joins both the spatial and bond edges, including transitive
connections through different fragments. All selected single particles
receive a label, as for clusters. Spatial and bond edges can join the
same owners without changing the result.

Every function returns labels in primary particle order. Unselected
particles and suppressed bond-free singletons return None. This is an
intentional native convention: particle ID zero is valid and must remain
a usable component label. JSON represents None as null. The source uses
zero for unassigned sites and requires positive particle IDs. For
positive-ID comparisons, replace native None with zero. Native keeps
IDs above 2^53 exact; it does not store component labels in floating point.

## Selected groups and fragment singletons

`ids` restricts the graph to a sequence of distinct known particle IDs;
None selects all particles. Sites outside the group cannot bridge two
selected sites. All labels reflect the current selection on every call.
An empty selection returns None everywhere.

The fragment singleton test uses the full supplied topology, following
the source implementation. A selected site bonded only to an unselected
site has a bond, so it retains its own label even with single=False.
Only sites with no bonds at all are suppressed. For example, selected A
with a single A-B bond and unselected B receives label A. Selected A and
C in an A-B-C chain remain separate when B is unselected.

## Bonds, exclusions and periodic copies

Bond input accepts two-ID rows, `SpecialBonds`, or `ImageSpecialBonds`.
Rows require known integer IDs. Ordinary self bonds fail; repeated and
reversed ordinary edges are normalized into one undirected link.
Explicit image self bonds are permitted when they have a valid nonzero
translation. Fragment and aggregate bond links ignore molecular pair
scaling factors: a bond exists even when its pair interaction is excluded.

Supply the active topology for the snapshot being analyzed. Changes to
that input immediately change fragments and aggregates. No force-law
inspection or automatic reaction/breakage inference is performed. If an
imported topology contains typed rows `(a,b,type)`, supply its active
`(a,b)` endpoint pairs.

Clusters and aggregate spatial links accept `special_bonds` separately.
A pair excluded in both LJ and Coulomb channels contributes no spatial
edge. Any nonzero factor retains the edge, without fractional graph
weights. Ordinary spatial exclusions use `SpecialBonds`; complete image
exclusions require `ImageSpecialBonds`. Supplied aggregate bond edges
remain active regardless of spatial exclusions.

Spatial `images=False` uses nearest images and the normal half-cell
cutoff rule. `images=True` includes every translation inside cutoff,
including self copies. Tilted and partially periodic cells are supported.
Explicit image topology validates translations against the state cell.
The resulting labels describe the graph of primary particle owners;
image translations distinguish spatial exclusions without creating new
primary labels. Repeated image copies of one owner share its label.

## Validation and resource settings

Cutoff must be positive and finite. `search` accepts auto, all or cell.
`max_images` defaults to 100000 candidate periodic translations per owner
pair and `max_pairs` to 1000000 accepted half pairs. Bond functions use
`max_bonds=1000000`, counting supplied rows before normalization. Invalid
IDs, topology rows, groups, singleton flags and limits fail clearly.
Ordinary spatial comparisons use Cartesian norms when squared cutoffs
underflow or overflow. Single-precision numeric inputs are normalized
before cutoff arithmetic.

Union and path compression find the exact component minimum. Native has
no communication-iteration or recursion-depth limit. The independent
archive includes a 10000-site reverse-ID chain and IDs above 2^60.

References are the combined [source manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_cluster_atom.rst)
and the implementations for [clusters](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_cluster_atom.cpp),
[fragments](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_fragment_atom.cpp) and
[aggregates](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_aggregate_atom.cpp).
The inspected source tree has no OPENMP/KOKKOS variants for these three
computes. The source propagates labels using floating-point arrays and
up to 100 distributed communication iterations. Native is a single-node
integer graph calculation.

Source spatial computes inherit force-neighbor exclusions; long-range
styles can retain pairs differently. Matched controls use pair_style
zero and explicit molecular weights. Source fragment/atom uses its
current special-neighbor topology, which its manual notes may retain
bonds broken by quartic forces. Native uses the explicit active graph
passed by the caller. No parent source was changed.

## Reproducible controls and continuation

The [archive](../benchmarks/results/connectivity/README.md) records
132 matched controls and 264 source frames, with exact integer labels.
Cases cover empty and bridged bond graphs, selected groups, singleton
options, both cutoff lengths, orthogonal/triclinic cells, zero/fractional/
Coulomb-only molecular factors and complete small-cell images.

Forty random graph/group controls use independent breadth-first traversal.
Four more checks cover extreme length units, wide integer IDs and the
long chain. Twelve point/sphere/asphere NVE/NVT/NPT/Langevin controls
recompute labels identically after exact restart. Analysis configuration
and explicit topology are supplied when analyzing each restored snapshot.
Unit tests also check topology changes, periodic wrapping, unselected
bridges, duplicate bonds and resource failures.
