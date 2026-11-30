# Boolean MDR boundaries

MDRContact accepts nested inside UnionRegion and IntersectionRegion walls.
Each exposed primitive face retains its own contact history. Internal
boundaries hidden by the operation exert no wall force:

```python
from matterweave import MDRContact, IntersectionRegion, PlaneRegion, MovingRegion

container = IntersectionRegion((
    MovingRegion(PlaneRegion((3.499, 0., 0.), (1., 0., 0.)),
                 displacement=('.000001*s', 0., 0.)),
    MovingRegion(PlaneRegion((0., 3.499, 0.), (0., 1., 0.)),
                 origin=(4., 4., 4.), angle='.00002*s')))
contacts = MDRContact(young=1000., yield_stress=3.,
                      region_walls=((container, None),), wall_dt=.0002)
```

All existing supported primitive leaves remain available: planes, inside
or outside spheres, open cylinders, inside capped cylinders, and inside
blocks and prisms. An outside sphere within an intersection can describe
a spherical exclusion. Boolean nodes use side='in'. A MovingRegion may
wrap an individual primitive leaf; each child may have its own translation,
origin, axis and angle. An outer MovingRegion wrapping an entire Boolean
tree and outside Boolean operations remain unsupported.
[Breathing leaves](breathing-regions.md) add variable-radius spheres and cylinders;
further primitive deformations remain extensions.
Boolean MDR walls require fully nonperiodic cells.

## Geometry and memory

Allowed-volume membership and exposed child surfaces follow the existing
[Boolean region rules](boolean-regions.md). A union hides a child surface
point that belongs to another child. An intersection retains the point
only when it belongs to every other child. The resulting normals and
curvature feed the [existing MDR response](mdr.md). For moving leaves,
the [rigid contact-point velocity](mdr-rotation.md) uses raw displacement
and angle differences over wall_dt, independently for each child.

Potential faces receive stable depth-first child/face paths. Every potential
leaf face reserves a memory slot even while hidden or too far away to
contact a particle. Lost contacts clear their own sliding, rolling,
twisting and plastic contact memory; a newly exposed face cannot inherit
another face's memory. Particle radius and shared plastic properties
retain their existing evolution. wall_count counts all potential faces,
and contact_history_size follows the existing 19+34*wall_count rule with
a minimum of 35.

The complete tree, child motion expressions, material and clock are
serialized in run files and checkpoints. No external region definitions
or input file are needed when restarting. The example
[JSON](../examples/mdr_boolean.json) and
[Python runner](../examples/mdr_boolean.py) exercise independently moving
planes. NVE, NVT, Langevin and multi-stage protocols retain exact phase
continuation, including active contacts.

```sh
PYTHONPATH=. python3 examples/mdr_boolean.py
PYTHONPATH=. python3 -m matterweave --input examples/mdr_boolean.json \
  --backend numpy --pressure --checkpoint boolean.npz
```

## Source conventions and checks

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [granular region wall manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_wall_gran_region.rst)
- [union surfaces and child velocities](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_union.cpp)
- [intersection surfaces and child velocities](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_intersect.cpp)
- [primitive transforms](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp)
- [wall history](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_wall_gran_region.cpp)
- [MDR particle response](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_granular_mdr.cpp)

The same exposed-primitive construction has the source manual's limitations
at new convex edges formed by Boolean operations. It does not construct
an additional exact closest-point surface at these edges. Coincident
outer faces may be discarded as hidden. Choose geometry that avoids
these ambiguous contact branches.

The pinned source's Boolean surface routines apply a rotating child's
forward transform after the child's own Region::surface already did so.
Native applies the rigid pose once. Matched static and translating controls
use the complete original source Boolean operation, with zero-angle
rotation keywords omitted. Rotating two-plane controls use equivalent
separate exposed source planes and unit axes. A distinct audit retains
the original rotating Boolean input and its observed mismatch; its frames
are excluded from matched totals. No parent LAMMPS source is modified.

The [validation archive](../benchmarks/results/mdr-boolean/README.md)
records matched source paths, independent integrated elastic foundations,
hidden-contact clearing, nested face identities and exact continuations.
The existing [source history-index audit](mdr-facets.md) also applies to
Boolean walls with three or more simultaneously changing contacts.
