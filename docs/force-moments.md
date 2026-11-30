# Group force, torque and power

`group_force`, `group_torque` and `force_moments` measure selected particle
forces, their moments about a specified origin and instantaneous power.
They use the standard library and accept explicit particle force rows or
a native Evaluation. The measurement does not evaluate a model or change
contact history.

```python
from matterweave import evaluate, group_force, group_torque, force_moments

evaluation = evaluate(state, potentials)
net = group_force(state, evaluation, ids=(0, 2))
orbital = group_torque(state, evaluation, ids=(0, 2))
full = force_moments(state, evaluation, ids=(0, 2), intrinsic=True)
print(full.force, full.orbital_torque, full.intrinsic_torque, full.power)

about_origin = group_torque(state, evaluation, origin=(0., 0., 0.))
```

The [example](../examples/force_moments.py) measures a closed force couple
or explicitly evaluates a native JSON run's configured potentials:

```sh
python3 examples/force_moments.py --out moments.json
python3 examples/force_moments.py --input polar.json --intrinsic
```

## Forces and torque origins

For the selected IDs, net force is the componentwise sum of the supplied
forces. Default torque origin is their mass-weighted unwrapped atomic
center. Explicit `origin=(x,y,z)` selects another unwrapped laboratory
point. The orbital torque is

    orbital_torque = sum((position_i - origin) cross force_i)

No minimum-image displacement or periodic image replication is applied.
Imported image flags therefore affect lever arms through State's unwrapped
coordinates. Moving the origin by d changes torque by minus d cross net
force. A pure force couple with zero net force has the same torque about
every origin. Finite sphere radii and body dimensions do not change this
orbital lever-arm definition.

Default intrinsic=False follows source torque(group,axis), which includes
force lever arms and excludes stored per-particle torque vectors. With
intrinsic=True, those intrinsic couples are added. Both contributions are
retained separately in the full result. This option is explicit because
the source inertia and angular-momentum functions include finite-body
terms, while its torque function still uses the orbital expression.

## Input samples and power

Force rows contain one finite Cartesian vector per primary particle.
Optional `torques` has the same layout. Alternatively an Evaluation supplies
both arrays; explicit torques cannot be combined with an Evaluation.
Missing torque samples are zero. Arrays include unselected rows, whose
values are validated but do not contribute. IDs must be known and distinct.
None selects all; an empty selection returns zero measurements.

Power is measured in the laboratory frame:

    power = sum(force_i dot velocity_i)

With intrinsic=True it additionally includes sum(torque_i dot omega_i).
Spheres use their world angular velocities. Ellipsoids use the world
angular velocity reconstructed from their quaternion, angular momentum
and principal moments. Point slots have zero angular velocity. Power is
independent of the torque origin, and a common velocity boost u adds u dot
net_force. For rigid orbital motion about a fixed origin, force power is
the corresponding angular velocity dotted with orbital torque, plus the
translational contribution. Units are native force, force times distance
for torque, and energy per time for power.

`ForceMoments` contains selected ids, origin, force, orbital_torque,
intrinsic_torque, total torque and power. With intrinsic=False the returned
intrinsic_torque is zero. `group_force` and `group_torque` calculate their
requested observable independently: a force-only query does not require
torque or power to be representable.

The supplied samples determine what is measured. Evaluation.forces are
the forces from that evaluation; an integrator or external operation may
apply additional force, constraint or thermostat terms later. To measure
a particular stored force phase, pass its actual saved rows. These
functions do not reconstruct missing forces or mutate the evaluated state.

## Numerical conventions and validation

Mass centers use scaled weights and relative coordinates, so their total
mass need not fit in a float and common translations do not require
subtracting large rounded absolute centers. Force products and sums must
be representable; invalid arrays, origins and nonfinite results raise
ValueError. Default max_atoms=1000000 bounds selected particles. Reciprocal
length/force unit checks span 1e-200 through 1e200. Point coordinates are
not squared to form torque moments.

Definitions follow the pinned
[group-variable manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/variable.rst)
and [Group::fcm/torque implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp).
These group functions share the base implementation rather than separate
suffix styles. Intrinsic torque and rotational power are native extensions;
source per-particle torque sums and torque-dot-angular-velocity reductions
provide independent controls for them.

The [benchmark](../benchmarks/force_moments.py) retains source input decks,
force/couple dumps, native metadata and
[results](../benchmarks/results/force-moments/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.force_moments --lmp /path/to/lmp \
  --out benchmarks/results/force-moments
```

Static controls prescribe particle forces and add a uniform electric
field, checking both the measured force samples and resulting group
moments. Groups, unequal masses, skew/unwrapped coordinates and finite
particle spin are covered. For source observations, body snapshots are
represented with their actual mass, world dipole and world angular
velocity in a sphere/dipole atom style; no integration or ellipsoid
dynamics equivalence is claimed by that static conversion.
Independent checks use 100-digit selected force and torque equations,
closed force couples and rigid-motion power. Point/sphere/body trajectories
in four ensembles retain every measured force moment exactly after
checkpoint continuation.
