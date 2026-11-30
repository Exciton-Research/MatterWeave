# Moving and rotated regions

`MovingRegion` wraps a native primitive or open container in a rigid
rotation followed by translation. It works with all RegionWall radial
laws, selections and work conventions. Numeric poses support arbitrarily
oriented geometry; mathematical expressions add linear drives,
oscillation and other prescribed motion.

```python
from matterweave import MovingRegion, PlaneRegion, RegionWall

region = MovingRegion(
    PlaneRegion(), displacement=(0.,0.,"v*s"),
    axis=(0.,1.,0.), angle="omega*s",
    parameters=(("v",.00003),("omega",.00002)))
wall = RegionWall(region)
```

```json
{"style":"region_wall",
 "region":{"shape":"moving", "region":{"shape":"plane"},
           "displacement":[0,0,"v*s"], "axis":[0,1,0], "angle":"omega*s",
           "parameters":[["v",0.00003],["omega",0.00002]]},
 "wall":{"style":"planar_wall", "method":"harmonic", "epsilon":0.2}}
```

## Clock and pose

The expression coordinate is `s = State.step - start_step`, using the
stored global integer step. `start_step` defaults to zero and anchors
phase; earlier steps use negative s. It is not an activation threshold.
`max(s,0)` can hold a drive before its reference step. Motion follows
the restricted [mathematical expression syntax](expression-walls.md),
with s replacing the wall-distance variable. Parameters are numeric
name/value pairs; formula values and first derivatives must remain finite.
No Python code or external variable provider is executed.

`displacement` has three numbers or formula strings, default (0,0,0).
`angle` is a number or formula, default zero, in radians. `axis` is a
nonzero three-component vector, default (0,0,1); it is normalized internally.
`origin` is the rotation point, default (0,0,0). The source parameters
are preserved so restart derives the same unit axis and operation order.
Nested moving wrappers are rejected; one motion may wrap any primitive
or an OpenRegion.

For primitive point q and displacement T, the transformed point is

```text
q_lab = R(angle)*(q-origin) + origin + T
```

Contacts transform the primary-image laboratory point inversely into the
primitive frame, evaluate surface distance and rotate its normal back.
Distances are invariant under this rigid motion. This moves the rotation
point by T as well, matching the source order: rotate, then translate.
Regions have no periodic copies, and the simulation cell itself is not
rotated or translated by this wrapper.

All rates are **per step**. At a fixed timestep dt, a physical velocity V
uses displacement `V*dt*s`; a physical angular speed uses `Omega*dt*s`.
The example v=.00003 and omega=.00002 correspond to speeds .03 and .02
at dt=.001. This clock is deliberate: restarting or changing protocol dt
retains the same step phase. If dt changes, the corresponding physical
velocity changes unless the prescribed step law accounts for it. There
is no automatically accumulated physical-time clock in this model.

## Driving work

`RegionWall.driving_derivative(state)` reports the explicit partial
derivative dU/dstep at fixed particle coordinates. It is zero for a fixed
region. For a moving region it evaluates

```text
sum_particles F dot [dT/ds + (dangle/ds)*unit_axis cross (x-origin-T)]
```

The velocity field may be evaluated at particle centers: its difference
from the velocity at each closest surface point is perpendicular to the
normal force and does no work. The sign gives energy supplied to the
particle system by the prescribed drive. Divide by fixed dt for physical
power, or integrate dU/dstep over the step coordinate for actuator work.
This is separate from the wall's opposite reaction force.

Driving work is not automatically accumulated in Frame energy. Moving
boundaries generally change total particle energy; thermostat/barostat
energy also has its usual separate contributions. The benchmark checks
fixed-cell NVE energy minus integrated driving work. For OpenRegion
reference mode, contact-count jumps retain their separate discontinuity;
the regular driving derivative does not add a missing impulsive jump.
Discontinuous drive formulas likewise require separate jump work; the
regular derivative does not account for their instantaneous energy change.
Use its additive mode for a continuous bounded-face energy.

## Simulation and continuation

The wrapper works in standard-library scalar evaluation/dynamics and
NumPy ensembles, including finite bodies and all existing pressure modes.
It applies center forces, without a new body torque. Minimization holds
the state's step and therefore its pose fixed. Expression strings,
parameters, clock origin, geometry and radial coefficients are embedded
in checkpoints; no new layout version is required. Protocol continuation
retains the global step even across a timestep change.

[Reproducible validation](../benchmarks/results/moving-regions/README.md)
includes 441 reference comparisons, 2331 snapshots and 315 exact restarts.
Seven primitive/open geometries cover linear translation, rotation and
sinusoidal shaking with all six analytic radial laws. Noncolloid NVE/NVT/
selected xy NPT trajectories match unmodified source motion; source
colloid discrepancies are retained and corrected in static cases only.

Independent tests check Cartesian and nine-component work derivatives,
the explicit clock derivative by phase perturbation, known plane poses,
scalar global steps, point/sphere/ellipsoid triclinic restart and deleted
protocol input with a changed timestep. Halving timestep reduces the
maximum energy-minus-driving-work error by a factor of four.

The local manual `doc/src/region.rst`, shared transforms and dynamic
dispatch in `src/region.cpp`, primitive region sources and
`src/fix_wall_region.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
[Hard Cartesian reflection](reflection.md) is available as a separate
integration operator. Boolean region combinations and deforming primitive
parameters remain separate work.

[BreathingRegion](breathing-regions.md) adds prescribed spherical and cylindrical
radius changes, analytic shape work and current MDR curvature/shape velocity.
It can be nested under rigid motion and used as a Boolean child.
