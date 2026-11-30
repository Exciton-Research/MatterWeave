# Cylindrical radial and axial chunk labels

`cylindrical_chunks` combines concentric circular shells with slabs along
one axis. Its labels feed existing chunk analyses, using the standard
library and the current State without modifying it.

```python
from matterweave import cylindrical_chunks, chunk_kinetics

bins = cylindrical_chunks(state, ('z', 'lower', .5),
                          (.375, .375), (.03125, .375), 4)
thermal = chunk_kinetics(state, bins.assignments, chunks=bins.labels)
print(bins.coordinates, bins.counts, thermal.temperature)

images = cylindrical_chunks(state, ('z', 'lower', .5),
                            (.375, .375), (.03125, .375), 4,
                            radial_images='cartesian', compress=True)
```

`axial` is an (axis,origin,width) triple following
[rectangular spatial chunks](spatial-chunks.md). Axial slabs follow cell
faces and vary fastest in the combined label. Radial labels increase
outward and vary more slowly. The cylinder's circular cross section lies
in the plane perpendicular to its world x/y/z axis, even in a tilted cell.
`center` supplies the two perpendicular coordinates, in ascending axis
order: y/z for x, x/z for y and x/y for z. `radii=(inner,outer)` must be
increasing and nonnegative; `bins` is the positive radial count.

Default units='reduced' scales axial coordinates by the cell, transforms
the radial center with the full cell, and scales radii by the first
perpendicular box length. units='box' uses physical distances. units='lattice'
requires explicit positive (x,y,z) spacings: each coordinate and axial width
scales with its own axis, while both radii scale with the first perpendicular
spacing. Tilted cells require reduced units because the axial grid follows
tilted faces. The source defaults to lattice units.

`bounds` controls the axial extent with the same symbolic/numeric rules as
spatial chunks. discard='yes' excludes owners outside either extent.
discard='no' clamps both dimensions. Default mixed clamps radial distances
and uses the spatial mixed rule along the axis. Exact outer radial edges
are outside the final shell; interior edges belong to the outer neighbor.
`ids` and optional `region` select contributors before either assignment.
Region motion uses State.step or an explicit step override. Excluded owners
retain label zero regardless of discard.

## Radial images and planar inputs

Owners fold into the actual primary cell before analysis. Default
radial_images='none' uses their ordinary physical perpendicular distance.
radial_images='cartesian' explicitly wraps perpendicular distance components
independently by the corresponding periodic box lengths, following the
source cylinder convention. It is not a closest-lattice-image distance
for a tilted box. The outer radius must not exceed half either periodic
perpendicular box length. Full center-image offsets are handled with a
finite remainder, without multiplying a large image index by the box length.
[Spherical chunks](spherical-chunks.md) instead provide a closest-cell-image
distance when their periodic option is enabled.

Default dimension=3 uses all coordinates. dimension=2 supports only the z
axis, requires selected-owner z=0 and cell xz=yz=0, and treats the axial
box as centered on z=0. Physical box/lattice axial coordinates span
[-Lz/2,Lz/2]; reduced axial coordinates put the plane at 0.5. This makes
the planar label and coordinate conventions explicit. No area/volume
normalization is inferred.

`CylindricalChunks` contains contributing ids, assignments, original_labels,
coordinates, counts, axis, physical center and radial_edges, axial_count,
axial_offset, axial_width, axial_units, radial_images and dimension. Each
coordinate row is (physical radial midpoint,axial midpoint); axial units
are reduced or physical box distances. Compression maps sorted populated
original labels onto 1..N and keeps their actual coordinates. Empty
compressed selections have no rows and all-zero assignments. Each call
rebuilds current membership without an averaging schedule or ID lock.

Distances use hypot. Default max_atoms=1000000 bounds the selected group;
max_chunks=100000 bounds radial-count times axial-count before compression.
Invalid geometry, unresolved edges and nonrepresentable requested results
raise ValueError. Computing labels does not require representable shell
volumes.

## Source comparisons and explicit differences

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_chunk_atom.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_chunk_atom.cpp).
No accelerator variant of this compute exists in the pinned tree.

Separate audits preserve these source differences:

* Source perpendicular component squaring loses radial labels at length
  scales 1e-200 and 1e200. Native retains finite distances with hypot.
* In a tilted cell, source independently remaps perpendicular Cartesian
  owner coordinates, including when radial pbc is disabled. Native keeps
  the actual primary position for radial_images='none'. At lengths (8,8,8),
  xy=4, owner (10,7,2) and a z cylinder at zero, source measures (2,7)
  while native measures (10,7).
* Source's cylinder-specific lattice scaling branch is unreachable because
  an earlier branch already handles the cylinder style. Native scales both
  perpendicular center coordinates and radii. An anisotropic lattice case
  has source labels (14,14,14,14) and native (6,6,2,10), checked against
  the converted physical geometry.
* Source checks the spherical sradmax member in its cylinder periodic-radius
  restriction. Four independent source runs accept radius 5 in a periodic
  perpendicular length-8 box. Native validates the actual cylindrical
  radius and rejects that input.
* Source's 2D checks conflict: its argument reader forbids z binning, while
  its cylinder constructor requires z in 2D. All three axes are rejected
  in the archived probes. Native planar z-cylinder behavior is therefore
  compared with an equivalent 3D source slab centered on z=0, with both
  dimensions recorded explicitly in each control.

Compressed source coordinate output also has the shared prefix behavior
documented by the [spatial-bin audit](spatial-chunks.md). Ordinary compressed
controls compare populations and original IDs, with midpoint coordinates
checked for uncompressed controls. Audits are excluded from matching errors.

```sh
PYTHONPATH=. python3 -m benchmarks.cylindrical_chunks --lmp /path/to/lmp \
  --out benchmarks/results/cylindrical-chunks
python3 examples/cylindrical_chunks.py --axis z --compress
```

The [benchmark](../benchmarks/cylindrical_chunks.py) retains raw data, decks,
screens, owner labels and
[results](../benchmarks/results/cylindrical-chunks/results.json). Controls
cover three axes, representations, groups, bounds/origins, discard modes,
unit systems, compression, regions and tilted/unwrapped cells. Matched
lattice controls use unit first-perpendicular spacing and zero radial
center so the independent scaling audit remains distinguishable. Closed
Cartesian grids and extreme unit changes provide independent checks. Twelve
native point/sphere/body ensemble continuations reproduce geometry, labels,
compression metadata and consuming chunk kinetics exactly after restart.
