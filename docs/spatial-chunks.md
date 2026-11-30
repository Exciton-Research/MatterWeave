# Spatial labels for chunk analysis

`spatial_chunks` assigns current coordinates to slabs, pencils or bricks.
Its positive labels feed chunk kinetics, mechanics, dipoles, correlations,
reductions and momentum correction. Label zero excludes an owner.
The calculation uses the standard library and leaves State unchanged.

```python
from matterweave import spatial_chunks, chunk_kinetics

bins = spatial_chunks(state, (('y', 'lower', .25), ('x', 'center', .5)))
thermal = chunk_kinetics(state, bins.assignments, chunks=bins.labels)
print(bins.coordinates, bins.counts, thermal.temperature)

occupied = spatial_chunks(state, (('x', 'lower', .25),), compress=True)
```

`dimensions` contains one to three (axis,origin,width) triples. Axes x/y/z
must be distinct and can appear in any order. Labels increase fastest in
the last configured dimension, following source chunk numbering. This
differs from [profile kinetics](profile-kinetics.md), whose flattened grid
varies fastest in x.

Default units='reduced' uses fractional cell coordinates, including tilted
cells. Lower and upper faces have values zero and one. units='box' uses
Cartesian distances and requires an orthogonal cell. units='lattice'
also requires an orthogonal cell and explicit positive (x,y,z) spacings;
widths and numeric origins/bounds scale with the corresponding spacing.
The source defaults to lattice units; native uses reduced units explicitly.

Origin can be lower, center, upper or a finite numeric value. Starting
from that origin, bins extend in both directions far enough to cover the
configured bounds. `bounds={'x': (lo,hi)}` restricts the requested extent;
None or lower/upper selects that side's current box face. Symbolic origins
refer to these effective bounds. Edge bins can extend past numeric bounds.

Periodic coordinates fold back into the primary cell before assignment,
including arbitrary complete image offsets. Nonperiodic coordinates remain
unwrapped. Interior bin boundaries belong to the bin on the higher side;
the upper edge lies outside the last bin. `discard` decides what happens:

* yes excludes an owner outside any configured bin extent.
* no assigns the nearest boundary bin in each out-of-range dimension.
* mixed, the default, clamps at symbolic box boundaries but excludes at
  numeric boundaries. It uses the actual edge of the first/last bin,
  which can lie beyond the requested numeric bound.

Only selected `ids` and owners inside optional `region` contribute.
Region selection follows [region kinetic analysis](region-kinetics.md),
including moving regions and default State.step or explicit step overrides.
Group/region exclusions remain zero regardless of discard. Open faces keep
the native enclosed-volume membership convention.

## Returned labels and metadata

`SpatialChunks` contains contributing ids, assignments in primary order,
original_labels, coordinates, counts, dimensions, bin_counts, offsets,
widths and units. The labels property is the consecutive output domain.
Coordinates are bin midpoints in configured axis order, rather than world
particle centers. Offsets and widths describe the complete configured grid.
Coordinates/offsets/widths use reduced units for reduced input and physical
distances for box/lattice input; the returned units field records that
coordinate system as reduced or box. dimensions retains the supplied
origin/width specification.

Default compress=False preserves every configured bin, including empty
ones. compress=True removes unpopulated bins and maps surviving original
labels, sorted in increasing order, onto 1..N. original_labels retains that
mapping, and coordinates refer to those surviving original bins. An empty
compressed selection has no output rows and all-zero assignments. Compression
uses the assignment group/region; a later chunk consumer can select an
independent contributing group.

Each call reads current positions, cell and region membership and rebuilds
the grid and labels. It does not implement a persistent chunk-ID schedule
or lock counts across averaging intervals. Save a chosen assignment
explicitly when a subsequent analysis requires fixed membership. Default
max_atoms=1000000 bounds the selection; max_chunks=100000 bounds the full
grid before compression. Invalid axes, bounds, spacings, widths and
nonrepresentable coordinates/counts raise ValueError before large allocations.

## Source comparisons

Definitions follow the pinned
[chunk/atom manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_atom.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_atom.cpp),
[property/chunk manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_property_chunk.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_property_chunk.cpp).
This API covers rectangular bin/1d, bin/2d and bin/3d assignment.
Spherical/cylindrical binning and persistent IDs are separate source modes.

Two separate audits preserve source metadata differences. With compression,
source property/chunk indexes the uncompressed coordinate prefix instead of
the original bin label. A surviving original bin 3 has native coordinates
(.75,.25), while source reports (.25,.25). Native retains the actual bin.
Source lattice-bound scaling also indexes dimension-list position instead
of physical axis in its constructor. A y-only grid with spacings (2,3,4),
width .5 and numeric bounds (1,2) should cover y=3..6: native centers are
3.75 and 5.25, while source creates one bin at 1.75. Native scales bounds
with the physical y spacing. No accelerator variants of these two source
computes are present in the pinned tree.

```sh
PYTHONPATH=. python3 -m benchmarks.spatial_chunks --lmp /path/to/lmp \
  --out benchmarks/results/spatial-chunks
python3 examples/spatial_chunks.py --axes y x --width .5 --compress
```

The [benchmark](../benchmarks/spatial_chunks.py) retains raw source data,
decks, screens, owner labels and
[results](../benchmarks/results/spatial-chunks/results.json). Static controls
compare labels, counts and uncompressed coordinates; compressed controls
compare labels, populations and original IDs. Moving-region controls compare
current owner labels and chunk count, which can vary between frames.
Cases include all origin/discard options, bounds, box/reduced/lattice units,
groups, empty/compressed selections, periodic/nonperiodic dimensions, finite
representations, two dimensions and tilted/unwrapped cells. Closed grid
numbering and lattice geometry supply independent checks. Twelve native
ensemble continuations reproduce the grid, assignments and consuming chunk
kinetics exactly after restart.
