# Open containers and two-sided surfaces

`OpenRegion(region, open_faces, mode="reference")` removes selected faces
from a block, tilted prism, cylinder or cone used by
[RegionWall](region-walls.md). Particles can enter and leave through those
openings. Remaining faces interact on both sides. The wrapped primitive's
`side` setting is ignored, matching the reference's open-container behavior.

```python
from matterweave import OpenRegion, BlockRegion, RegionWall, PlanarWall

open_box = OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)), open_faces=(6,))
wall = RegionWall(open_box, PlanarWall(method="harmonic", epsilon=.1, cutoff=1.4))
```

```json
{"style":"region_wall",
 "region":{"shape":"open", "open_faces":[6], "mode":"reference",
           "region":{"shape":"block", "bounds":[3,7,3,7,3,7]}},
 "wall":{"style":"planar_wall", "method":"harmonic", "epsilon":0.1,
         "cutoff":1.4}}
```

Face numbers are one-based and must be distinct:

| Primitive | Face numbers |
| --- | --- |
| Block / prism | 1 xlo, 2 xhi, 3 ylo, 4 yhi, 5 zlo, 6 zhi; prism labels follow its untilted faces |
| Cylinder / cone | 1 lower cap, 2 upper cap, 3 lateral surface, for any axis |

At least one face must be removed. Removing every existing face gives no
contacts, energy or force. Infinite cylinders can have absent axial ends;
only finite caps and the lateral surface contribute. Nested OpenRegion,
sphere, plane and ellipsoid wrappers are rejected. Those primitives do
not have the supported removable-face structure.

## Reference contact selection

Default `mode="reference"` follows the source's open-region dispatch.
Strictly inside the primitive volume, all remaining interior face contacts
are considered within the radial cutoff. Outside or on an open boundary,
the nearest point on the remaining finite faces supplies at most one
contact. Boundaries of a remaining face can still supply edge/rim forces;
an opening does not remove its neighboring rims.

Because contact count changes, reference mode can jump in energy at the
opening. A top-open box with a particle near both xlo and ylo feels two
walls just below the top, but only the nearest finite face just above it.
Tests measure that jump explicitly. Cartesian forces are the derivatives
within each unchanged contact branch; no globally conserved trajectory
energy is claimed across such switches. This is a contact-selection
convention, independent of timestep resolution.

Inside prism contacts retain the reference's perpendicular face-plane
distances. Inside cone caps retain axial plane distances. Exterior
contacts instead use bounded faces. The source's y-cone cap direction
and region/colloid discrepancies remain as described in
[additional shapes](region-shapes.md); native geometry keeps the correct
direction and conservative radial law.

## Additive bounded-face energy

`mode="sum"` uses each remaining finite face on both sides, adding its
radial energy. Caps use nearest points on their bounded disks, prism/block
faces use bounded parallelograms/rectangles, and lateral surfaces use
bounded axial segments. Energy stays continuous at an opening for
continuous shifted radial laws; there is no inside/outside contact-count
switch. This native mode is independently validated rather than described
as reproducing reference open-container trajectories.

The normal is the normalized vector from the closest point on each face
to the particle. These forces differentiate the summed distance-based
energy. A nonunique active normal is rejected, as for the closed
primitives. A center exactly on a remaining face raises an error. Colloids
also reject contact when their surface touches/penetrates a remaining face.
Existing radial discontinuities and nonsmooth expression functions retain
their documented behavior in either mode.

## Engine integration and validation

Analytic, table and expression radial laws, selections, reactions and
wall/position/none virials use ordinary RegionWall settings. All geometry,
face lists, mode and radial coefficients are embedded in checkpoints.
Scalar evaluation/dynamics and NumPy ensembles, finite bodies, protocols
and restart use the same engine interfaces. Periodic points use the primary
image; remaining faces do not get replicated across cell boundaries.

[Reproducible results](../benchmarks/results/open-regions/README.md) contain
363 reference comparisons, 1893 snapshots and 255 exact continuations,
plus an 11-frame passage comparison and its restart. Open blocks/prisms,
all-axis tubes/frusta, finite caps and completely removed surfaces are
tested with six analytic laws. The known source colloid corrections are
recorded separately from raw values. Reference cone caps are open in the
all-axis cases, avoiding the source's active y-cap defect.

Independent tests check energy and all nine coordinate-work derivatives
in both modes, outside edge projections, ignored side settings, removed
faces, reference energy jumps, continuous additive energy and staged
pressure continuation through the opening. In additive mode, halving the
timestep reduces passage energy error by approximately four.

Definitions were checked against `doc/src/region.rst`,
`doc/src/fix_wall_region.rst`, `src/region.cpp` and the block/prism/cylinder/
cone region sources at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
[MovingRegion](moving-regions.md) can translate and rotate these containers.
[Hard Cartesian reflection](reflection.md) is available separately.
Boolean combinations remain separate work.
