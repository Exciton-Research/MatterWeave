# Thermal scattering at hard walls

`ThermalWalls` (`thermal_walls`) adds diffuse, Maxwell and
Cercignani-Lampis-Lord (CLL) scattering of particle centers. It acts after
drift and before new force evaluation, using the same integration hooks
as [hard reflection](reflection.md).

```python
from matterweave import ThermalWalls

wall = ThermalWalls((("zlo",1.),("zhi",7.)), temperature=.4, seed=938,
                    method="cll", accommodation=(.3,.7,.8),
                    velocity=(.1,-.2,0.))
```

```json
{"style":"thermal_walls", "walls":[["zlo",1],["zhi",7]],
 "temperature":0.4, "seed":938, "method":"cll",
 "accommodation":[0.3,0.7,0.8], "velocity":[0.1,-0.2,0]}
```

The planes are fixed laboratory coordinates. The specified velocity is
a tangential conveyor velocity; it must have zero normal component for
every configured face. Temperature is energy per particle, with kB=1,
and must be nonnegative. Use separate models for different face
temperatures or velocities. Optional `particles` selects integer IDs
(row indices in array/run-file input); `at_edges` captures numeric box
edges. Normals must be nonperiodic and periodic lattice vectors tangent.

## Conditional velocity laws

Let theta=T/m, U be the tangential wall velocity, v the incident velocity,
and n the direction from the plane into the allowed half-space. Each
collision uses independent standard normal variables Z and Rayleigh
radius R=sqrt(-2 log u), with u strictly between zero and one.

- `diffusive`: each outgoing tangent is U+sqrt(theta) Z; the inward normal
  speed is sqrt(theta) R. This is the flux distribution, whose normal
  second moment is 2 theta, rather than the bulk Maxwell distribution.
- `maxwell`: one Bernoulli decision with probability `accommodation`
  selects complete diffuse scattering; otherwise reflection is specular.
  The decision is shared by all three velocity components.
- `cll`: a tangential coefficient a gives outgoing mean
  (1-a)v+aU and variance a(2-a)theta. Normal coefficient b gives inward
  speed hypot(sqrt(1-b)|v_n|+sqrt(b theta)Z1,sqrt(b theta)Z2).
  This is the Rice distribution, with second moment (1-b)v_n^2+2b theta.

Maxwell accommodation lies in [0,1]. CLL accepts a scalar, broadcast to
all axes, or three Cartesian coefficients. A normal coefficient must
lie in [0,1]; tangential coefficients may lie in [0,2]. If multiple face
normals use an axis, that axis must satisfy the normal bound. Zero
accommodation gives specular reflection, all-one CLL gives diffuse
scattering, and tangential coefficient two gives reflection about U
without tangential noise. At zero temperature the same formulas give
their deterministic limits. `diffusive` requires accommodation one.

`sample_velocity(incident,mass,face,particle_id,step)` exposes the kernel
for an incident velocity directed through a configured plane.

## Collision positions, integration and restart

A crossing is detected at the end of drift. The incident flight is
rewound to its intersection with the plane; the new velocity advances
the particle through the remaining flight time. Tangential positions
therefore change when the tangential velocity changes. Faces are visited
once in the supplied order, matching the source's algorithm. Small
timesteps must resolve collisions and bulk forces; `mode="fold"` is
rejected for this stochastic operator. It does not solve an arbitrary
sequence of thermal collisions within one drift.

All source and array dynamics hooks, point/sphere/ellipsoid centers,
transverse pressure control and protocol continuation are supported.
Angular state is unchanged. RATTLE and minimization are rejected. A
zero-step evaluation returns zero continuous wall energy, force and
virial; it does not scatter an initial out-of-bounds particle. No wall
heat or collision impulse is automatically added to the energy or
pressure records; explicit velocity changes give these exchanges.

Random draws are keyed by seed, absolute global step, face and particle
ID. The positive integer seed and all wall parameters are embedded in
checkpoints. Reordering scalar particles or selecting a subset does not
change another particle's draw. Native continuation through future
collisions is exact without a saved mutable generator state. The step
clock continues across protocol stages. Two identical model definitions
produce identical draws; choose distinct seeds for independent models.

## Source conventions and validation

The manual `doc/src/fix_wall_reflect_stochastic.rst`, implementation
`src/EXTRA-FIX/fix_wall_reflect_stochastic.cpp` and Gaussian/Rayleigh/
Bessel samplers in `src/random_mars.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The source keyword is `ccl`; native `cll` is canonical and accepts `ccl`
as an alias. Its implemented tangential formula supports coefficients
up to two, although the manual lists only zero to one. The source diffuse
Rayleigh sampler rejects zero temperature; native limits remain defined.
The source forbids triclinic boxes; native geometry instead checks that
all periodic vectors are tangent, allowing compatible tilted cells.

Source RANMAR streams depend on process order and are not the native
streams. Seed-matched random trajectories are not claimed. The
[reproducible comparison](../benchmarks/results/thermal-walls/README.md)
checks 240,000 collisions per engine against analytic conditional moments,
42 deterministic-limit trajectories against LAMMPS and 45 exact native
continuations. Tests additionally check equilibrium flux, mass scaling,
zero-temperature limits, collision geometry, selections and all three
particle kinds across supported ensembles.
