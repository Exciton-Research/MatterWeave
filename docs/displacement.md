# Configuration displacements and rotations

`translate_particles`, `displace_particles`, `displace_ramp`,
`displace_random` and `rotate_particles` return transformed State
snapshots. They use the standard library and preserve particle IDs,
velocities, world spin variables and other metadata. Rotation additionally
updates selected finite-body quaternions.

```python
from matterweave import (
    translate_particles, displace_particles, displace_ramp,
    displace_random, rotate_particles)

state = translate_particles(state, (.25, -.5, .75), ids=(0, 2))
state = displace_ramp(state, 'x', (-.1, .2), 'y', (1., 4.))
state = displace_random(state, (.1, .2, .3), 81797)
state = rotate_particles(state, (1., 2., 3.), .37, origin=(2., 2., 2.))

offsets = tuple((.01*i, 0., 0.) for i in range(len(state.ids)))
state = displace_particles(state, offsets)
```

The [example](../examples/displacement.py) transforms a small fixture or
native JSON state:

```sh
python3 examples/displacement.py --style random --out moved.json
python3 examples/displacement.py --input bodies.json --style rotate --angle .37
```

## Translation and displacement fields

`translate_particles` adds one Cartesian vector to selected unwrapped
positions. `displace_particles` accepts one vector per primary owner,
including unselected owners, and applies selected rows. This supports
displacement fields prepared from particle expressions or other data
without a source-script variable parser. Field values are supplied for
the same input snapshot and are applied together.

None selects all IDs. Empty selections return the original State.
Default dimension=3 applies all components. dimension=2 ignores a supplied
translation/field z component and preserves stored z coordinates, as the
source move style does. No masses or force parameters enter these moves.

Optional lattice=(sx,sy,sz) supplies positive spacings. Translation and
field components are multiplied by their respective spacings. Without
lattice, displacements use native distance units. These spacings are
explicit and are not inferred from a material structure.

## Ramps and seeded random moves

`displace_ramp` adds a clamped linear displacement along one Cartesian
axis as a function of a coordinate axis. Axes accept x/y/z or 0/1/2.
Endpoint bounds may increase or decrease; equal coordinate endpoints are
rejected. Out-of-range coordinates receive the appropriate endpoint
displacement. With lattice spacings, displacement bounds scale along the
displacement axis and coordinate bounds along the coordinate axis.
dimension=2 disallows displacing z.

Ramp coordinates default to primary-box positions, following source
displace_atoms ramp. wrapped=False uses stored unwrapped coordinates.
The resulting displacement is always added to the original unwrapped
position, preserving its original image offset. These definitions share
the [clamped ramp field](velocity-bias.md).

`displace_random` independently seeds a Park/Miller stream from each
selected coordinate using the source signed-byte Jenkins hash, then
performs five warmup draws and samples uniform offsets in each supplied
amplitude interval. Signed amplitudes are supported; a negative amplitude
reverses the deterministic sample. The same coordinate and seed give the
same stream, so coincident positions also receive the same sampled
offsets. Neither mass nor particle ID enters this geometry seed.

Seed is a positive signed-32-bit integer, including 2147483647 for this
hashed mode. Primary coordinates are used by default; wrapped=False hashes
unwrapped positions. Already primary coordinates retain their input bits.
As in [velocity geometry streams](velocity-initialization.md), coordinate
roundoff and platform byte order can change the hash. Exact source controls
use binary-exact cell and coordinate values. In dimension=2, z amplitude
must be zero and only two displacement samples are consumed; the third
draw convention used for velocity creation does not apply here.

Amplitude is multiplied by a bounded unit sample, so twice the amplitude
does not have to be representable. Default max_draws=10000000 counts all
warmup and displacement uniform draws across the call. Limit failures do
not mutate the original State.

## Rigid configuration rotation

`rotate_particles(state,axis,angle,origin=...)` follows the right-hand rule
about a nonzero axis through origin. Angle is in radians; source
displace_atoms rotate uses degrees. Lattice spacings scale only origin,
not the direction vector. Axis normalization scales by its largest
component before forming a norm, preserving directions with components
as small as 1e-200 or as large as 1e200. The rotation itself uses scaled
lever arms and compensated sums.

Rotation acts on unwrapped positions, matching source's explicit unmap
before rotation. It composes the rotation quaternion with each selected
finite ellipsoid's existing body-to-world quaternion. Point slots retain
their quaternion metadata, and spheres have no orientation quaternion.
In dimension=2 the axis must be parallel to z; stored z coordinates remain
unchanged. A zero angle returns the original State after parameter
validation.

Velocities and world angular velocity/angular momentum remain fixed,
including when orientations rotate. This is a configuration operation,
rather than a rotation of the complete dynamical phase. For an anisotropic
body its spin energy can therefore change with orientation at fixed world
angular momentum. Body-attached model directions follow their quaternion;
separate laboratory-vector inputs are not transformed automatically.

## Images, state and numerical bounds

State coordinates remain unwrapped. Cell lengths, tilts and periodic flags
are unchanged, and no image-counter capacity is imposed by these snapshot
operations. Source remaps primary coordinates and image flags after its
command; comparisons use source xu/yu/zu. Native does not resize shrink-wrap
boxes, redistribute owners or delete particles outside nonperiodic bounds.
It also retains contact-history and constraint metadata without rebuilding
them for the changed geometry. The caller controls any needed preparation
for subsequent dynamics.

Default max_atoms=1000000 bounds selected particles. Invalid groups,
fields, dimensions, lattice spacings, axes and nonrepresentable positions
raise ValueError. Transforms are immutable: only a successfully returned
State contains the requested changes.

## Source and independent validation

Conventions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/displace_atoms.rst),
[command implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/displace_atoms.cpp)
and [geometry-seeded RNG](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/random_park.cpp).
The command has no separate accelerator suffix. Its quaternion dispatch
and orbital/world-spin conventions were checked for points, spheres,
ellipsoids and mixed ellipsoid/point slots.

Separate source audits retain squared-axis overflow and underflow. A
finite axis 1e200 becomes a zero normalized direction in source, scaling
offsets by cos(angle) instead of rotating them. Its erroneous positions
match that closed prediction exactly. An axis 1e-200 is rejected as zero.
Native produces the same valid rotation as axis 1 in both cases. The
source fix move normalization has the same squared-norm form; native
MovingRegion already uses the scaled normalization.

The [benchmark](../benchmarks/displacement.py) retains decks, raw coordinate,
velocity, spin and quaternion dumps, native states and
[results](../benchmarks/results/displacement/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.displacement --lmp /path/to/lmp \
  --out benchmarks/results/displacement
```

Matched controls cover all move styles, per-particle variable fields,
lattice units, every ramp axis pair, selected/empty groups, long periodic
translations, tilted/unwrapped coordinates, two dimensions and finite-body
orientation updates. Source orientation probes are initialized and
recreated after transformation to ensure fresh same-step output. The
reported frame count covers transformed source snapshots; before dumps
are retained for velocity/spin preservation checks.
Independent checks use 100-digit Rodrigues matrices, closed ramps and
extreme axis/length units. Unit tests additionally verify force covariance
for an open central-pair system. Twelve native ensemble continuations
produce identical transformed states after restart without altering the
integrated trajectories themselves.
