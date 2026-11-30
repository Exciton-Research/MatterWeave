# Cones, tilted prisms and ellipsoids

`ConeRegion`, `PrismRegion` and `EllipsoidRegion` extend
[RegionWall](region-walls.md) to the remaining primitive region shapes.
All support inside/outside confinement, analytic/table/formula radial laws,
selected particles, reactions, wall traction or nine-component coordinate
work, scalar/NumPy evaluation and embedded restart. Shapes stay fixed in
laboratory coordinates when the simulation cell changes.

```python
from matterweave import ConeRegion, PrismRegion, EllipsoidRegion, RegionWall

cone = ConeRegion(axis="z", center=(5.,5.,5.), radii=(3.,0.), lower=2., upper=8.)
prism = PrismRegion(bounds=(3.,7.,3.,7.,3.,7.), tilts=(.8,.5,-.4))
ellipsoid = EllipsoidRegion(center=(5.,5.,5.), semiaxes=(3.,2.5,2.), side="out")
potential = RegionWall(ellipsoid)
```

JSON uses region shapes `cone`, `prism` and `ellipsoid` with the same
parameter names. Set `side` to `in` or `out`; the default is `in`.
All coordinates/lengths use the run's chosen units. Geometry and original
parameters are reconstructed deterministically on restart.

## Cone and frustum contacts

`axis` is x, y or z. `center` supplies the two transverse coordinates;
its axial component is ignored. `lower` and `upper` are absolute finite
coordinates along that axis and must increase. `radii=(lower_radius,
upper_radius)` are nonnegative and cannot both be zero. Equal positive
radii give a cylinder; one zero gives a cone apex. Defaults are axis z,
center zero, radii (1,0), lower -1, upper 1.

An axial cross section reduces nearest-surface calculations to a line
segment in (radial distance, axial coordinate). Interior particles can
interact with the lateral segment and both cap planes. Like LAMMPS,
interior caps use axial plane distance, even when the perpendicular
projection falls beyond the end disk. Exterior particles use the nearest
point among the lateral segment and bounded end disks, including rim or
apex contacts. A zero-radius cap is handled as a point without dividing
by its length. Nonunique active normals on the interior axis are rejected.

The native y-axis cap direction is y. The reference's interior y-cone
routine instead writes cap displacement in z while using its y distance
for energy. The benchmark preserves raw force/pressure errors and separately
moves the cap force/traction to the correct axis for static comparisons.
Reference trajectories use midpoint contacts with inactive caps, so they
do not claim agreement across that incorrect reference force law.

The reference also projects onto a zero-length line segment for a
zero-radius exterior cap. The resulting NaN can replace the otherwise
valid nearest apex and then omit the contact. Six uncorrected apex
diagnostics record the disagreement. Native apex distance/normal are
checked directly and against energy derivatives.

## Tilted prism contacts

`bounds=(xlo,xhi,ylo,yhi,zlo,zhi)` describes the untilted lengths and
origin. `tilts=(xy,xz,yz)` defines vectors (lx,0,0), (xy,ly,0),
(xz,yz,lz), exactly as a restricted triclinic cell. Defaults are bounds
(-1,1,-1,1,-1,1) and zero tilts. Bounds must increase and inverse lengths
must remain finite. Region tilts do not change the simulation cell.

Interior contacts use perpendicular distances to all six face planes,
matching the reference, including simultaneous forces near a corner.
Exterior contacts minimize Euclidean distance over the bounded prism.
The solver enumerates face, edge and vertex possibilities. Each face
projection uses orthogonal vector projections rather than squared normal
equations; the minimum feasible candidate is the unique convex projection.
Tests verify feasibility and the projection's optimality conditions.
With zero tilts the result reduces to BlockRegion.

## Ellipsoid closest points

`center` defaults to zero and `semiaxes` to (1,1,1). All semiaxes must
be positive; squared ratios must remain representable. The surface is
axis aligned. The wall uses actual closest surface distance, not a radial
intersection from the center.

For centered point p and semiaxes a, a regular closest point satisfies

```text
q_i = a_i^2*p_i/(a_i^2+lambda)
sum_i (q_i/a_i)^2 = 1
```

Axes are scaled before solving. Outside lambda is nonnegative; inside
it lies above -min(a_i^2). The solver shifts to
`t=lambda+min(a_i^2)` and brackets a monotone root, retaining resolution
near the interior pole. Cases with a zero component on a shortest axis
can attain the pole itself. Those cases are solved separately; a
nonunique closest point supplies no arbitrary normal. RegionWall rejects
a nonzero active force there, while permitting inactive or zero-force
contacts. Near-axis tests reach coordinate components of 1e-200.

Each unique contact normal is the normalized vector from the nearest
surface point to the particle. Forces differentiate the distance-based
energy by the closest-point optimality condition. An independent
80-digit Lagrange-multiplier solve verifies distances/normals. Equal
semiaxes reduce to SphereRegion.

Native lookup filters the actual distance against the radial cutoff.
The reference first tests auxiliary ellipsoids with axes a +/- cutoff;
native evaluation does not depend on that preliminary shell approximation.
The reference also skips the center. Nonunique-normal behavior follows
the same explicit convention as the other native primitives.

## Validation and remaining region features

[Reproducible benchmark](../benchmarks/results/region-shapes/README.md)
records 225 cases and 855 snapshots: 219 matched/corrected comparisons,
six uncorrected reference-apex diagnostics, and 105 exact trajectory
continuations. Cone caps/apices, all cone axes, tilted prism edges/corners,
ellipsoid axis permutations, six analytic radial laws and NVE/NVT/selected
xy NPT are exercised. Source region/colloid corrections remain separate
from its raw differences, as documented for the earlier region milestone.

Cartesian and all nine work derivatives also cover table/formula laws.
New primitive checkpoints continue under triclinic pressure control.
The previous 158-case/530-snapshot region benchmark remains unchanged.

Manual/source references at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026) are
`doc/src/region.rst`, `doc/src/fix_wall_region.rst`,
`src/region_{cone,prism,ellipsoid}.cpp`, the shared projection in
`src/region.cpp` and `src/fix_wall_region.cpp`.
[OpenRegion](open-regions.md) adds selected open faces and two-sided
remaining surfaces. [MovingRegion](moving-regions.md) adds translation and
rotation. [Hard Cartesian reflection](reflection.md) is available separately.
[Boolean unions and intersections](boolean-regions.md) are available as
separate composite regions, with explicit child-surface contact rules.

[BreathingRegion](breathing-regions.md) adds prescribed spherical and cylindrical
radius changes, analytic shape work and current MDR curvature/shape velocity.
It can be nested under rigid motion and used as a Boolean child.
