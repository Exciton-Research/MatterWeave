# Rotating MDR boundaries

MDRContact now accepts MovingRegion angle expressions for every supported
primitive region, including multi-face blocks, prisms and capped cylinders.
Rotation can be combined with translation:

```python
from matterweave import MDRContact, BlockRegion, MovingRegion

container = MovingRegion(BlockRegion((3.499, 4.501)*3),
                         origin=(4., 4., 4.), axis=(1., 2., 3.),
                         angle='.00002*s', displacement=('.000001*s', 0., 0.))
contacts = MDRContact(young=1000., yield_stress=3.,
                      region_walls=((container, None),), wall_dt=.0002)
```

The axis specifies direction and is normalized. Angles are radians; their
expressions use s=step-start_step. Existing material, radius-growth,
friction, membership and [face-history rules](mdr-facets.md) remain.

## Contact-point velocity

At global step zero, imposed velocity is zero. Later steps use differences
of the raw prescribed displacement and angle at the current and preceding
integer steps. With the supplied wall_dt, the rigid wall velocity is

```text
v_wall = displacement_difference/wall_dt
       + angular_speed * unit_axis cross (contact_point - origin - displacement)
angular_speed = raw_angle_difference/wall_dt
contact_point = particle_center - distance * normal
```

Using the surface contact point matters for sliding. The particle center
has a different lever arm. Raw angles retain full turns even when two
orientations are geometrically equal. Angle differences, rate conversion,
lever arms and cross products use dimensional rational products before
the final relative velocity is rounded. A finite angular speed can survive
a bare angle difference outside floating range.

The current pose supplies normals and face membership. Relative wall
velocity enters the dashpot and sliding slip. As in the pinned source,
particle spin supplies the sphere contact arm and rolling/twisting input;
the wall's prescribed angular rate is not introduced as a second particle
spin. Its contact-point velocity already supplies the moving-surface slip.
Pure translation retains the existing arithmetic.

## Periodic coordinates and continuation

Each periodic lattice translation must leave the current geometry invariant:
tangent to a plane or parallel to an open cylinder's current axis. Bounded
regions require nonperiodic cells. A rotation that breaks this condition
raises ValueError when evaluated.

For permitted periodic directions, primary-cell coordinates are used for
region geometry and wall velocity, matching source remapping. This matters
for a rotating plane: velocity varies by contact position within the
primary cell, while particle winding must not change the imposed slip.
Orthogonal and skew-cell source controls cross a periodic boundary during
active contact. The prescribed field follows the source's primary-cell
convention rather than an unwrapped global rotating-plane field.

Checkpoint input embeds axis, origin, raw angle/translation expressions,
parameters and wall_dt. Existing particle memory and force/torque caches
retain the integration phase. No extra mutable pose history is needed.
NVE, NVT, nuclear Langevin and compatible selected-axis NPT retain exact
continuation, including active multi-face contacts across protocol stages.
Changing runtime dt still must agree with wall_dt.

The [input](../examples/mdr_rotation.json) and
[Python example](../examples/mdr_rotation.py) show rotating block confinement:

```sh
PYTHONPATH=. python3 examples/mdr_rotation.py
PYTHONPATH=. python3 -m matterweave --input examples/mdr_rotation.json \
  --backend numpy --pressure --checkpoint rotation.npz
```

## Source references and audits

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [region rotate manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/region.rst)
- [region pose, velocity and remapping](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp), rotate,
  set_velocity, surface and velocity_contact
- [granular region walls](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_wall_gran_region.cpp)
- [particle spin and slip](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/granular_model.cpp)

Source pose rotation normalizes its axis, while set_velocity multiplies
the angular rate by the raw axis vector. Native consistently normalizes
both. Matched source controls explicitly pass unit axes. A separate raw-
axis audit with vector (1,2,3) retains maximum force difference .15765;
the equivalent unit-axis source differs by only 2.334e-13. This distinction
is not hidden inside the matched trajectory totals.

A second snapshot-only audit changes raw angle from 1e308 to -1e308 with
wall_dt=1e308. Source emits nonfinite forces after its angle subtraction
overflows. Native retains relative speed 4 and finite instantaneous
forces. This uses zero-step force evaluations; it does not demonstrate a
trajectory with an enormous timestep. The initial failed dump-reset setup
is retained and explicitly marked invalid as arithmetic evidence.

The [archive](../benchmarks/results/mdr-rotation/README.md) retains 377
unchanged-source controls and 30537 matched frames, with 180 additional
explicit tighter-root consistency controls. All ordinary source comparisons
meet the original 1e-8 bound, including adhesive cases. Twenty-seven
100-digit surface-velocity checks and 398 exact continuations cover raw
angles, contact lever arms, initial orientation, periodic winding,
composite regions, baths and a deleted-input protocol. The inherited
[source face-index and adhesive-tolerance audits](mdr-facets.md) remain
available separately. [Boolean MDR walls](mdr-boolean.md) add nested exposed
surfaces and independent child motion. [Variable-radius regions](breathing-regions.md)
add spherical and cylindrical deformation; further deformations remain extensions.
