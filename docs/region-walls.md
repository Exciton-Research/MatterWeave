# Fixed geometric region walls

`RegionWall` (`region_wall`) combines a fixed geometric region with a
native radial wall law. Supported regions are spheres, arbitrary planes,
axis-aligned blocks and axis-aligned cylinders with optional finite caps.
[Cones, tilted prisms and ellipsoids](region-shapes.md) add the other
primitive shapes using the same radial laws and work conventions.
Each can confine particles on its inside or outside. Analytic,
[tabulated](tabulated-walls.md) and [expression](expression-walls.md) wall
energies are evaluated at the surface distance, with analytic Cartesian
forces and explicit traction/coordinate-work moments.

```python
from matterweave import RegionWall, SphereRegion, PlanarWall

container = RegionWall(
    SphereRegion(center=(5.,5.,5.), radius=3., side="in"),
    PlanarWall(method="lj93", epsilon=.3, sigma=.8, cutoff=2.5))
```

```json
{"style":"region_wall",
 "region":{"shape":"sphere", "center":[5,5,5], "radius":3, "side":"in"},
 "wall":{"style":"planar_wall", "method":"lj93", "epsilon":0.3,
         "sigma":0.8, "cutoff":2.5},
 "virial_mode":"wall"}
```

Regions and radial laws are immutable native objects. JSON specifications
use `shape` for geometry and a registered wall `style` for the radial law.
The nested law supplies only radial parameters: set particle selection
and virial mode on RegionWall. Nested face/position overrides are rejected.
The default radial law is PlanarWall's LJ 9-3. Multiple region walls can
be added to bulk interactions or other wall terms.

## Geometry and contacts

| Python / JSON shape | Parameters |
| --- | --- |
| `SphereRegion` / `sphere` | `center=(0,0,0)`, positive `radius=1`, `side="in"` |
| `PlaneRegion` / `plane` | `origin=(0,0,0)`, nonzero `normal=(0,0,1)`, `side="in"` |
| `BlockRegion` / `block` | `bounds=(-1,1,-1,1,-1,1)` in xlo,xhi,ylo,yhi,zlo,zhi order, `side="in"` |
| `CylinderRegion` / `cylinder` | `axis="z"`, `center=(0,0,0)`, positive `radius=1`, `lower=None`, `upper=None`, `side="in"` |

Side can be `in` or `out`. Plane inside is the side toward its normal;
the normal need not have unit length. Its original components are
preserved in checkpoints and its unit normal is derived deterministically.
Cylinder center supplies the two transverse coordinates; its axial
component is ignored. End positions are absolute coordinates on that
axis; null omits the corresponding cap and axial bound. Finite bounds
must increase. All supplied numbers must be finite.

Each contact returns positive distance d and a unit normal directed into
the allowed region. A radial inward force F(d) gives Cartesian force
F(d)*normal. Interior blocks sum contacts from every face within the
cutoff. Interior cylinders can have simultaneous lateral and cap
contacts. Outside blocks/cylinders use the nearest point on the solid,
including edges/corners, so their directions blend continuously there.
Particles on or outside the allowed domain are rejected even if no
surface lies inside the cutoff. Selection excludes unselected particles
from both forces and domain checks.

At a sphere center or cylinder axis, the nearest lateral normal is not
unique. An active nonzero radial force there raises a clear error;
inactive contacts or a zero radial force are allowed. This avoids assigning
an arbitrary Cartesian direction. The reference skips lateral contacts
there, including their energy; native behavior differs explicitly.

Periodic coordinates are evaluated in the primary cell image. The
region itself stays fixed and has no periodic copies: a particle does
not interact with the region across a periodic boundary. Translating
coordinates by cell lattice vectors preserves evaluation. Positions,
centers and cap coordinates are in the run's units and do not move when
the simulation cell changes.

The six analytic wall laws retain the equations and stable cutoff shifts
of [PlanarWall](planar-walls.md). Colloid requires a positive selected
sphere radius and rejects a surface touching/penetrating a wall. This
uses the flat colloid law at nearest surface distance; it is not an
integration over a curved solid's volume. Center forces exert no body
torque on spheres or ellipsoids.

## Pressure, input files and continuation

`virial_mode="wall"` tallies each contact displacement d*normal outer
particle force, matching the reference for the five noncolloid laws.
This traction tensor is symmetric because displacement and force are
parallel. `position` instead tallies the primary Cartesian position outer
each force, retaining all nine components for cell work with a fixed
region. It can differ from the traction tensor. `none` excludes external
wall moments. `reaction_force(state)` is opposite the summed particle
force on all selected contacts.

Standard-library scalar evaluation, minimization and dynamics are
supported. NumPy adds all normal/shear pressure modes, thermostats,
sphere/ellipsoid dynamics, protocols and exact restart through ordinary
engine interfaces. For fixed-region cell deformation, choose position
work when that is the intended mechanical work law; traction comparisons
are not a claim that it is the derivative for every cell deformation.

Nested `tabulated_wall` file paths are relative to the run file, for example
`"wall":{"style":"tabulated_wall","file":"wall.dat","section":"WALL"}`.
File samples and every region/radial setting are embedded in checkpoints.
Continuation does not need the original files. Nested table files and
Gaussian charge exponent files now join the CLI's protected input paths,
so a checkpoint output cannot overwrite these potential inputs.

[OpenRegion](open-regions.md) permits selected faces to be removed.
[MovingRegion](moving-regions.md) adds rigid motion and arbitrary orientation.
[Hard Cartesian reflection](reflection.md) is available separately.
Separate [Boolean region objects](boolean-regions.md) provide nested
unions/intersections, complements and moving child surfaces.

## Reference differences and validation

Definitions were checked against local `doc/src/region.rst`,
`doc/src/fix_wall_region.rst`, `src/region_{sphere,plane,block,cylinder}.cpp`
and `src/fix_wall_region.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).

The source's region/colloid routine differs from the analytic planar
colloid law in three ways: it applies the opposite force, uses a positive
attractive energy term and subtracts a radius-independent offset
`epsilon*sigma^6/(7560*rc^9)-epsilon/(6*rc^3)`. Native colloid instead
keeps the conservative planar law with its per-radius cutoff shift.
The benchmark records raw discrepancies, and separately compares
same-coordinate forces after their sign change and energies after the
closed-form attraction/offset correction. Those comparisons are static;
they do not claim reference colloid trajectories match native dynamics.

[Reproducible benchmark](../benchmarks/results/region-walls/README.md)
contains 158 cases, 530 snapshots, 62 exact restarts and two 343-particle
confined LJ fluid trajectories. Independent tests cover all eight region
side combinations with six analytic laws and user table/formula laws,
Cartesian gradients, all nine work derivatives, edges/corners, selected
IDs, periodic images and finite-body triclinic restart. Native colloid
NVE energy error decreases fourfold when its timestep is halved.

[BreathingRegion](breathing-regions.md) adds prescribed spherical and cylindrical
radius changes, analytic shape work and current MDR curvature/shape velocity.
It can be nested under rigid motion and used as a Boolean child.
