# Hard reflecting boundaries

`ReflectingWalls` (`reflecting_walls`) supplies fixed Cartesian specular
reflection during dynamics. After the position drift, a crossing center
is mirrored back and its normal velocity is reversed, before the new
forces are evaluated. Tangential velocities, charges, particle shape and
angular state are unchanged by the reflection operator.

```python
from matterweave import ReflectingWalls, Cell

cell = Cell((8.,8.,8.), periodic=(True,True,False))
walls = ReflectingWalls((("zlo",1.),("zhi",7.)))
```

```json
{"style":"reflecting_walls", "walls":[["zlo",1],["zhi",7]],
 "mode":"single"}
```

Wall positions are fixed laboratory coordinates in the run's units.
`ReflectingWalls.at_edges(cell,faces,...)` captures zero-origin cell edges
as numeric coordinates. Low planes reflect centers below the plane; high
planes reflect centers above it. Exactly on a plane, no reflection occurs.
Faces must be distinct and paired lower/upper planes must be ordered.
Optional `particles` selects IDs, or row indices in array/run-file input.

The wall normal must be nonperiodic, and every periodic lattice vector
must be tangent to the plane. This also handles permitted tilted cells
without reflecting an arbitrary periodic image. NumPy callers should
supply a Cell with the intended periodic flags. A scalar cluster can
omit the simulation cell.

## Single-pass and multiple-crossing modes

Default `mode="single"` matches `fix wall/reflect`: visit the supplied
face list once in that order. If a center crosses a plane by delta, it
is returned inside by delta and its normal velocity changes sign. A
large overshoot can leave it beyond another plane which was already
visited. Face order matters in that case, exactly as in the reference.
The benchmark records both orders for a large overshoot.

`mode="fold"` instead folds coordinates into each paired interval,
handling any number of free-flight crossings in one drift. Velocity
parity tracks the number of reflections; unpaired planes still reflect
once. The doubled interval width must remain finite and positive.
This native mode is checked against an independent triangular-wave
billiard solution over many crossings. Reference trajectory comparisons
for fold mode use one crossing, where both algorithms agree.

Both modes preserve kinetic energy at a fixed-wall reflection. With
smooth bulk forces, this drift-then-reflect algorithm is the reference's
primitive splitting algorithm: collision energy error is generally
first order in dt, while ordinary collision-free velocity Verlet remains
second order. Fold mode resolves multiple geometric crossings but does
not make the force-integrated collision step an event-driven solver.
Resolve interactions with the timestep appropriate to the system.

## Force, pressure and supported integration

This is a discrete integration operator, not a soft wall potential.
Ordinary `evaluate` and a zero-step run return zero continuous wall
energy, force and virial without modifying coordinates. `.reflect(state)`
returns the reflected state when called explicitly; integration invokes
it only after drift. Initial coordinates are not silently projected.
No impulse pressure is automatically added to the global pressure tensor,
matching the reference fix. A collision impulse can be measured from the
mass-weighted velocity change of an explicit reflection.

Scalar NVE/Langevin and NumPy NVE/NVT/Langevin or permitted pressure
ensembles compose reflection with ordinary bulk interactions. Sphere
and ellipsoid centers are supported, retaining their angular state.
These are center reflections, not radius/orientation-aware surface
collisions; use soft/contact walls for that geometry. Transverse xy
pressure control with nonperiodic z and z reflection planes is supported.
Pressure control cannot make a reflected normal periodic.

Hard reflection with RATTLE is rejected because mirroring individual
coordinates would invalidate the molecular constraints. Minimization is
also rejected. Positions and velocities are reflected before neighbor
rebuilds and before evaluating position/velocity-dependent interactions.
An array custom integrator's initial hook is followed by reflection,
then force evaluation and its final hook.

Wall definitions, mode and selections are embedded as native model
parameters in checkpoints. Existing point/sphere/ellipsoid layouts are
reused; restart does not need external boundary callbacks. Protocols
retain the boundary definitions across ensemble changes.

## Validation and references

[Reproducible benchmark](../benchmarks/results/reflection/README.md)
compares 42 trajectories and 284 snapshots with 42 exact restarts.
Cases include six faces, selections, corners, face order, NVE/NVT/
selected xy NPT and four 256-particle interacting LJ fluid trajectories.
Force comparisons after collisions verify integration ordering.

Independent tests check specular velocities and kinetic energy, the
exact free billiard, source-style one-pass overshoot, cell/selection
validation, scalar/array composition, sphere/ellipsoid ensembles and
deleted-input protocol continuation. The billiard benchmark has maximum
position error 2.45e-14 over 101 snapshots and zero kinetic-energy error.
An accelerated collision-phase sweep shows the expected first-order
primitive splitting energy behavior.

The local manual `doc/src/fix_wall_reflect.rst` and implementation
`src/fix_wall_reflect.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
Diffuse, Maxwell and CLL reflection are available through
[ThermalWalls](thermal-walls.md). Moving hard planes and curved hard
reflection remain separate work; moving soft region walls are already
available through [MovingRegion](moving-regions.md).
