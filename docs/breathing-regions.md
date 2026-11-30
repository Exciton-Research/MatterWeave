# Variable-radius region walls

BreathingRegion prescribes the radius of a spherical or cylindrical
surface as a function of the absolute simulation step. Its center, axis
and optional cylinder caps come from the wrapped primitive:

```python
from matterweave import BreathingRegion, SphereRegion, MDRContact

surface = BreathingRegion(SphereRegion((4., 4., 4.), 2.),
                          'R-a*s', parameters=(('R', 2.), ('a', .000002)))
contacts = MDRContact(young=1000., yield_stress=3.,
                      region_walls=((surface, None),), wall_dt=.0002)
```

The radius is absolute, replacing the primitive's radius at each step.
It accepts a positive finite number or a scalar expression. Expressions
use s=step-start_step, radians and the same functions and named parameters
as [rigid motion](moving-regions.md). start_step defaults to zero and
does not delay evaluation: earlier steps use negative s. The prescribed
radius must remain positive and finite whenever evaluated.
sample(step) returns the current radius and its analytic derivative per
step; at_step(step) returns the corresponding ordinary primitive.

Both inside and outside spheres and cylinders retain their existing
membership and contact rules. Cylinder cap positions stay fixed; only
the radial surface changes. MovingRegion may wrap a BreathingRegion to
combine translation, rotation and radius change. Breathing leaves may
also appear in nested Boolean trees. OpenRegion wrapping a breathing
primitive, changes of center/cap positions and general surface deformation
remain separate extensions.

## Conservative walls and MDR

RegionWall accepts breathing surfaces with the existing analytic,
expression and tabulated radial wall laws. Its force and virial use the
instantaneous geometry. driving_derivative reports explicit dU/dstep,
including the analytic radius derivative and composed rigid motion.
As with other prescribed boundaries, mechanical energy alone need not
be constant: the changing surface performs work.

MDRContact uses the current radius in its curved effective radius and
contact geometry. Its damping and sliding use a finite-difference surface
velocity, matching the granular convention:

```text
radius_speed = (radius(step)-radius(step-1))/wall_dt
v_shape = radius_speed * outward_radial_unit
v_wall = v_rigid_at_contact + v_shape
```

At global step zero, imposed MDR surface velocity is zero. Changing a
radius leaves the number and identity of face slots unchanged. Fixed
cylinder caps have no shape velocity. The radial normal follows the
current rotated cylinder axis. Dimensional radius differences, timestep
conversion and velocity combination use rational products before final
rounding. A positive wall_dt is required even when the radius formula
is currently constant, and an advancing runtime timestep must match it.
Existing primitive and [Boolean MDR restrictions](mdr-boolean.md) remain.

## Serialization and continuation

The JSON shape is breathing, with region, radius, parameters and
start_step fields. The complete expression and underlying primitive are
embedded by region_spec, potential serialization and checkpoints; no
new mutable radius history or checkpoint format is needed. A saved
absolute step supplies the same preceding radius on continuation.
Fixed-radius wrappers retain the primitive integration exactly.

The [example input](../examples/breathing_regions.json) and
[Python runner](../examples/breathing_regions.py) combine spherical
contraction, translation and rotation:

```sh
PYTHONPATH=. python3 examples/breathing_regions.py
PYTHONPATH=. python3 -m matterweave --input examples/breathing_regions.json \
  --backend numpy --pressure --checkpoint breathing.npz
```

## Source conventions and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [variable region shapes](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/region.rst)
- [sphere shape and velocity](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_sphere.cpp)
- [cylinder shape and velocity](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_cylinder.cpp)
- [contact velocity assembly](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp)
- [granular region wall](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_wall_gran_region.cpp)

Source Region::velocity_contact assigns its local contact-coordinate
array only in the rotation branch before passing it to shape velocity.
Matched source inputs therefore include a zero-angle rotation for pure
radius changes, which initializes those coordinates. Earlier inputs
without that flag are preserved as failed setups and are not treated
as numerical references. Their observed values depend on uninitialized
data. The source binary itself is unchanged.

Source cylindrical shape velocity also suppresses its original global
axis component even after the cylinder rotates to a new axis. Native
uses the actual current radial normal. Source matched rotations use the
cylinder's own axis; a separate transverse-rotation audit records the
original source mismatch. It is excluded from matched totals. Native
tests independently check the transformed normal and shape velocity.

The [archive](../benchmarks/results/breathing-regions/README.md) contains
231 matched source controls and 21351 frames: 198 MDR trajectories and
33 conservative wall trajectories. Ninety-nine independent velocity and
integrated-foundation checks and 254 exact continuations cover current
curvature, caps, adhesion, modular friction, composed motion, nested
surfaces and a deleted-input protocol.
