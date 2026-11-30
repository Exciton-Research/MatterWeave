# Boolean region volumes and surfaces

`UnionRegion` / region shape `union` combines child allowed volumes.
`IntersectionRegion` / shape `intersect` keeps their common volume.
Each accepts at least two distinct `regions` and optional `side="in"`
or `"out"`. Children can be primitive, open, moving or nested Boolean
regions. Their own side choices are retained, so an intersection with
an exterior sphere can cut a spherical cavity from a block.

```json
{"style":"region_wall", "region":{"shape":"intersect","regions":[
  {"shape":"block","bounds":[2,10,2,10,2,10]},
  {"shape":"sphere","center":[6,6,6],"radius":1.5,"side":"out"}
]}, "wall":{"style":"planar_wall","method":"harmonic",
              "epsilon":0.1,"cutoff":1.8}}
```

The [example](../examples/boolean-regions.json) contains independently
moving plane children. All geometry and motion formulas are embedded in
native specifications, protocols and checkpoints. The existing
`RegionWall` radial laws, selections and work conventions apply.

## Volume and contact rules

`region_contains(region, point, step=0)` supplies volume membership for
all supported primitive and composite regions. Boolean objects also
have `contains(point, step=0)`. Side-in geometric boundaries count as
inside for this volume query; side-out complements exclude them, matching
source membership. Wall contact evaluation still rejects an exposed
zero-distance surface or a point outside the complete allowed volume.
A hidden child boundary inside another allowed child does not by itself
invalidate a union point.

Contacts follow exposed child surfaces. For an interior union, a child's
candidate surface point is removed if another closed child contains it.
For an interior intersection, that surface point must belong to all
other children. Exterior composites use De Morgan's rule: complement
each child and interchange union/intersection. Child objects are
immutable; evaluating a complement does not change their side settings.

Open-face regions retain their closed geometric volume for membership
and their own two-sided contact behavior. Source union clipping ignores
an open child when deciding whether another child's wall is hidden;
intersection clipping still checks its volume. Native retains those
rules, together with the chosen native open-region `reference` or `sum`
contact mode.

This is an exposed-child-surface contact construction, not a general
closest-distance solver for the complete Boolean boundary. It does not
create new contacts at intersections of child surfaces. Candidate
clipping can change the energy discontinuously when an exposed surface
becomes hidden. Coincident boundary pieces follow the child clipping
rules rather than a geometric boundary-remeshing operation; duplicate
child definitions are rejected. Forces and work differentiate each
retained smooth contact branch. An arbitrary crossing of a clipping
boundary is not promised to conserve mechanical energy.

## Motion and driving work

Moving children are transformed independently before exposure tests in
world coordinates. A `MovingRegion` can also move an entire Boolean
object, with its child motions retained. Each transform is applied once;
velocities compose in the corresponding frame.

`RegionWall.driving_derivative(state)` sums force dotted with each active
surface's boundary velocity per step. It uses separate contact velocities
because two equal and opposite forces can cancel while their moving
walls still do net work. A uniform rigid wall velocity is insufficient
for independently moving children. Explicit rates remain per step;
multiply physical rates by the timestep when defining motion formulas.
The [moving-region clock and work conventions](moving-regions.md) apply.

## Source differences and validation

The [archived benchmark](../benchmarks/results/boolean-regions/README.md)
contains 90 matched source controls, 810 frames and 90 exact NVE/NVT/
selected-axis NPT continuations. They cover sphere/block unions and
intersections, differences, nesting, exterior volumes, open children,
independent child translations and harmonic/Morse/LJ 9-3 walls.
Maximum position/force/energy differences are below
`9.78e-15` / `3.96e-11` / `9.82e-13`; cells agree exactly here.

The unmodified source exterior-union implementation flips child sides
but uses the wrong exposed-surface rejection test. Near one of two
disjoint spheres, it reports zero wall energy and force. Native instead
agrees with the independent harmonic result E=0.64 and F=(1.6,0,0).
Matched source trajectories for exterior unions use the mathematically
equivalent explicit intersection of complemented children. The original
source union input/output remains archived separately.

Source Boolean parents can also transform an already transformed child
contact again when that child's rotation flag is set. A pure translation
with an explicit zero-angle `rotate` keyword reproduces this discrepancy:
source energy agrees while force differs by `1.61e-4` in the archived
control. Native applies each pose once and agrees with the independent
plane force within `9.72e-17`. Matched pure-translation source controls
omit that unused rotate keyword. Native child rotations and composed
motion are checked independently through energy and driving-work
derivatives.

An independent two-wall work balance includes separate translation and
rotation rates. After subtracting integrated actuator work, its energy
error decreases by ratios `4.000003` and `4.000001` on halving dt.
Unit tests cover Boolean algebra and De Morgan identities, every
primitive's volume boundaries, hidden child surfaces, nested inactive
children, open faces, Cartesian/full nine-component work derivatives,
balanced-force driving work, serialization and deleted-file protocol
continuation.

References: LAMMPS [region manual](https://docs.lammps.org/region.html),
[region walls](https://docs.lammps.org/fix_wall_region.html), source
`src/region.cpp`, `region_union.cpp`, `region_intersect.cpp`, the primitive
region implementations, and `fix_wall_region.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
