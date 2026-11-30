# Curved and translating MDR boundaries

MDRContact accepts region_walls entries containing a region and its surface
energy. PlaneRegion supports arbitrary normals; SphereRegion supports inner
and outer surfaces; CylinderRegion supports inner and outer lateral surfaces
without end caps. [Multi-face confinement](mdr-facets.md) adds inside blocks,
prisms and cylinder end caps.

```python
from matterweave import MDRContact, PlaneRegion, MovingRegion

wall = MovingRegion(PlaneRegion(), displacement=(0., 0., '.000002*s'))
contacts = MDRContact(young=1000., yield_stress=3.,
                      region_walls=((wall, None),), wall_dt=.0001)
```

None inherits the particle surface energy. Existing Cartesian walls and
region walls can be combined in one homogeneous material. Every region
entry has one history slot per surface and particle. Inside blocks/prisms
and capped cylinders reserve stable slots for all their faces. [Boolean boundaries](mdr-boolean.md) add exposed nested surfaces; [rigid rotation](mdr-rotation.md) is supported.

## Geometry and contact mechanics

Region membership determines the confining side. Centers must remain in
the allowed region, and active contacts require a defined normal. Periodic
coordinates use primary-cell remapping, and lattice translations must leave
the current surface unchanged. A plane permits tangent translations, an open cylinder
permits translations along its axis, and a spherical boundary requires a
nonperiodic cell. Tilted cells follow the same vector tests.

Wall normal response retains the [MDR rigid-flat construction](mdr.md):
only the particle side contributes, with the wall large-deformation force
multiplier and the existing plastic, bulk, adhesive and radius-growth
memory. Boundary curvature changes the effective radius used by modular
sliding, rolling and twisting resistance:

```text
plane:           Reff = R
sphere:          Reff = R / (1 +/- R/Rwall)
open cylinder:   Reff = R / (1 +/- R/(2*Rwall))
```

The plus sign applies outside a convex boundary and minus inside a
confining boundary. The factor of two for cylinders follows the source's
mean-curvature convention. The denominator must remain positive and the
result finite. Full particle radius remains the surface torque arm.
Wall forces retain zero global pressure virial, matching source behavior.
The existing plastic model reports zero conservative potential energy.

## Prescribed motion and its clock

MovingRegion displacement expressions use s=step-start_step. Translation
can vary by step; [angle expressions](mdr-rotation.md) add rigid rotation.
Supply wall_dt to
convert one-step displacement differences to physical surface velocity.
The runtime contact timestep must equal this value. A mismatch raises
ValueError, including after a protocol stage changes dt.

At global step zero the wall velocity is zero. Later velocities use
(displacement(step)-displacement(step-1))/wall_dt. The motion origin
start_step changes expression coordinates, and does not reset the velocity
history. Native reconstructs this difference directly from embedded motion
instead of mutable wall-position storage. This preserves continuation from
an arbitrary saved step. A newly created source region at a nonzero step need not contain the
preceding embedded pose; its first velocity can therefore differ.

Relative particle/wall velocity feeds both the MDR dashpot and tangential
slip. Contact normals and all nonlocal particle properties use the current
surface geometry. Fixed regions require no clock. Changing wall_dt does
not automatically rescale displacement expressions.

## Input, state and continuation

The [input](../examples/mdr_regions.json) combines a translating plane and
a fixed curved enclosure. The [Python example](../examples/mdr_regions.py)
reports forces, radii and particle memory:

```sh
PYTHONPATH=. python3 examples/mdr_regions.py
PYTHONPATH=. python3 -m matterweave --input examples/mdr_regions.json \
  --backend numpy --pressure --checkpoint surfaces.npz
```

Normalized JSON embeds each region, motion expression, parameter and
surface energy. Each region wall adds the same 34 memory values as a
Cartesian wall, following the Cartesian entries in particle self rows.
The existing MDR memory marker and checkpoint formats retain these values,
the complete model, current radii and cached force/torque phase. Parent
files and source JSON are unnecessary after embedding. Fixed-cell NVE,
NVT and nuclear Langevin are supported; selected-axis NPT can control
periodic directions that leave the boundary invariant.

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [wall/gran/region manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_wall_gran_region.rst) and
  [force/contact implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_wall_gran_region.cpp)
- [MDR nonlocal wall updates](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_granular_mdr.cpp)
- [MDR normal response](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/gran_sub_mod_normal.cpp)
- [effective radius and torque geometry](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/granular_model.cpp)
- [sphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_sphere.cpp), [cylinder](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_cylinder.cpp)
  and [moving-region velocity](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp) implementations

The [archive](../benchmarks/results/mdr-regions/README.md) retains 240 matched
source trajectories and 38640 frames, 33 independent elastic-foundation
checks and exact continuation across the geometry and resistance matrix.
The largest source/native force difference is 4.959e-12. A separate audit
retains a 1.088e-5 initial-force difference for an already overlapping
plastic wall after the harness's additional source run-zero setup. Matched
trajectories begin with a gap and cross into contact; this audit is kept
separate from their agreement results. Native initial elastic forces retain
the independent foundation convention documented for MDR.
