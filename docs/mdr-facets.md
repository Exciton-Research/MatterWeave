# MDR confinement by several region faces

MDRContact region_walls accepts inside BlockRegion and PrismRegion objects,
and inside CylinderRegion objects with either or both end caps. The model
assigns independent contact memory to every face while retaining one shared
particle volume, area, bulk response and apparent radius.

```python
from matterweave import MDRContact, BlockRegion, MovingRegion

container = MovingRegion(BlockRegion((3.499, 4.501)*3),
                         displacement=('.000002*s', 0., 0.))
contacts = MDRContact(young=1000., yield_stress=3.,
                      region_walls=((container, .01),), wall_dt=.0002)
print(contacts.wall_count)  # six face slots
```

Cartesian walls and other supported region walls can be combined with these
containers. A region entry's surface energy applies to all its faces; use
separate plane entries for differing face energies. The homogeneous MDR
material, finite-sphere and translation-clock restrictions remain those of
[curved MDR regions](mdr-regions.md).

## Face geometry and identity

Blocks and prisms reserve six slots, ordered x-low, x-high, y-low, y-high,
z-low, z-high in the region's local lattice coordinates. A capped cylinder
reserves the lateral surface followed by its lower and upper cap when
present. Cylinder cap normals and effective radii are planar; the lateral
surface retains the source mean-curvature radius of twice the cylinder
radius. Geometry is evaluated at the current prescribed translation.

Each slot retains its own shear, rolling, twisting and 27-value MDR normal
history. Changing which faces are active never reassigns a surviving face's
memory to another face. Inactive contacts clear their own slots. All faces
contribute to the same nonlocal sums before the forces are evaluated.
Native block dynamics agree exactly with its six separate Cartesian walls
for the tested trajectories. The geometry uses the existing MDR sum of
individual cap contributions, rather than introducing a new exact solid-
intersection volume model.

Particle centers must remain inside the complete region. Bounded blocks,
prisms and capped cylinders require nonperiodic cells. Outside blocks/prisms,
outside capped cylinders remain unsupported. [Boolean regions](mdr-boolean.md)
add exposed nested surfaces and independent child motion.
[Rigid rotation](mdr-rotation.md) is supported. Open outside-cylinder and sphere behavior is unchanged.

## State, input and continuation

wall_count now reports physical face slots, including Cartesian entries.
Particle self rows contain the original 18 properties, then 34 values per
face and the existing format marker. Thus one six-face block uses the same
223-value payload as six Cartesian walls. A capped cylinder with both caps
uses 121 values. Serialized model input retains the original region object;
its stable face layout is reconstructed on loading.

Checkpoints retain complete face histories, current radii, cached force/
torque phase and bath state without a format change. Fixed-cell NVE, NVT,
nuclear Langevin and staged protocols support these bounded containers.
A changed runtime timestep still must match wall_dt. The
[example input](../examples/mdr_facets.json) and
[Python example](../examples/mdr_facets.py) show moving block confinement:

```sh
PYTHONPATH=. python3 examples/mdr_facets.py
PYTHONPATH=. python3 -m matterweave --input examples/mdr_facets.json \
  --backend numpy --pressure --checkpoint faces.npz
```

## Source indexing and numerical audits

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [wall/gran/region manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_wall_gran_region.rst)
- [contact mapping](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_wall_gran_region.cpp), update_contacts
- [nonlocal wall-history use](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_granular_mdr.cpp)
- [adhesive Newton solve](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/gran_sub_mod_normal.cpp)
- [block](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_block.cpp), [prism](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_prism.cpp) and
  [cylinder](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region_cylinder.cpp) face geometry

In the pinned source, c2r is filled from history slot to geometric contact
index, then consumed in the reverse direction. These maps differ for a
three-cycle permutation. An archived block first differs from its six
separate source planes at step 26; maximum force difference is .37494.
Native follows stable geometric face identity. An isolated source build
reversing the two assignments reduces the block/native force difference
to 1.999e-15. Rebuilding the original archive reproduces the unmodified
binary's sampled values exactly. The parent source tree was not edited.

Source adhesive Newton iteration also has absolute residual tolerance
1e-10, while native brackets its stable root. In the new confinement matrix,
unchanged-source adhesive force differences reach 2.921e-7. A separately
identified audit build changes that tolerance to 1e-14; its maximum force
difference is 3.595e-11. The original source results are retained as audits,
and are not reported as unchanged-source agreement. Both isolated patches
and their build procedure are archived.

The [archive](../benchmarks/results/mdr-facets/README.md) compares 120
unchanged-source controls with equivalent separate primitive faces, and
120 adhesive controls with the explicitly tightened source. Each set
contains 19320 matched frames. Eighteen independent foundation checks cover
corner normals and cap forces; 251 continuations include a deleted-input
protocol. Intermediate native/source equality is asserted only for the
specified source representation and tolerance variant.
