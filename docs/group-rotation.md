# Collective group rotation

`group_rotation` calculates a group's collective angular velocity and
rotational energy from its inertia and angular momentum. It handles
linear groups and finite particles without NumPy. Convenience functions
`group_angular_velocity` and `group_rotation_energy` return the two main
observables directly.

```python
from matterweave import group_rotation, group_angular_velocity

motion = group_rotation(state, intrinsic=True)
print(motion.angular_velocity, motion.kinetic_energy, motion.rank)
print(motion.residual_angular_momentum)
print(group_angular_velocity(state))
```

The [example](../examples/group_rotation.py) measures a rigidly rotating
two-sphere group or a native JSON input:

```sh
python3 examples/group_rotation.py --intrinsic --out rotation.json
python3 examples/group_rotation.py --input examples/snap.json
```

## Definition and singular groups

The calculation solves L=I*omega using the symmetric inertia tensor about
the selected mass center. A scaled Jacobi calculation determines its
principal moments and axes. Native retains positive moments greater than
or equal to eigen_tolerance times the largest moment, then computes

```text
omega = sum_retained axis * (axis.L)/principal_moment
K_rotation = sum_retained (axis.L)^2/(2*principal_moment)
```

This is the minimum-norm angular velocity in the retained rotational
subspace. Default eigen_tolerance=1e-12 makes the rank decision relative
to the group's inertia rather than an absolute value in chosen units.
Zero retains every positive resolved principal value. Values must be in
[0,1). A linear point group has rank two: rotation about its own line
has no positional signature, so that component of omega is zero. Empty,
coincident and singleton point groups have rank zero and zero energy.

`GroupRotation` returns selected ids in primary order, inertia,
angular_momentum, angular_velocity, kinetic_energy, rank and
residual_angular_momentum. The residual is L minus its projection on the
retained axes. It exposes momentum discarded by the tolerance; it can also
contain ordinary roundoff from the principal-axis projection. Inertia order
is Ixx,Iyy,Izz,Ixy,Iyz,Ixz. Omega has inverse-time units and kinetic energy
has mass*velocity^2 units.

For a rigidly rotating configuration the calculated energy is its kinetic
energy about the mass center. For general motion it is the collective
rotational component associated with the retained modes. It does not
impose a rigid constraint or alter the trajectory.

## Intrinsic spin, groups and periodicity

Default intrinsic=False uses particle centers and orbital momentum,
matching the source omega() group variable. That source variable still
uses point-center rotation even though its inertia()/angmom() measurements
include finite particle contributions.

`intrinsic=True` adds sphere and oriented ellipsoid inertia and spin,
following [group rotational moments](mass-rotation.md). A single sphere
then returns its spin angular velocity; a single ellipsoid returns its
world-frame angular velocity. Mixed point/ellipsoid slots are supported.

`ids` selects distinct known particles. All coordinates are unwrapped;
periodic crossings and cell changes are included directly, without
minimum-image distances or extra copies. A common translation or velocity
boost leaves the collective rotational motion unchanged mathematically.
The current masses and selected coordinates are measured at every call.

## Numerical conventions and source difference

Tensor normalization and separate mantissa/exponent division avoid
unnecessary underflow or overflow in the angular-velocity solve. Tests
cover independent mass, length and velocity scales from 1e-50 to 1e50.
An additional case retains a tiny positive principal value and a resolved
1e-300 angular velocity when a premature intermediate division would
underflow.

Nearly linear configurations are ill-conditioned: small rounding changes
in transverse positions or velocities can have a larger effect on the
angular velocity about their long axis. Native unit tests compare these
cases with 100-digit moments of the actual input floats; their tolerance
accounts for that conditioning. Retaining unresolved tiny modes with a
zero eigenvalue tolerance does not recover information absent from the
coordinates.

The source chooses direct inversion when the dimensional determinant of I
exceeds 1e-6. Otherwise it diagonalizes and removes moments below 1e-6
times the largest. Consequently a pure unit change can alter its retained
modes. An archived near-linear configuration gives source omega_x=0 at
length scales 0.1 and 1, then approximately 0.1 at scale 10. Native's
relative rank and omega_x approximately 0.1 remain consistent. The source
branch and projected-axis formula predict the raw outputs independently.

Default max_atoms=1000000 bounds the selected group. Invalid parameters,
groups and unrepresentable projected moments, angular velocities or
energies fail clearly. Very small physical energies can round to zero.
The measurements contain no persistent state, so identical completed
trajectory snapshots give identical results after checkpoint continuation.

## Source references and validation

Conventions were checked against the pinned
[group-variable manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/variable.rst),
[group reductions and inversion](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp)
and [omega() dispatch](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/variable.cpp).
The [benchmark](../benchmarks/group_rotation.py) stores raw inputs, source
results, native principal-mode measurements and
[results](../benchmarks/results/group-rotation/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.group_rotation --lmp /path/to/lmp \
  --out benchmarks/results/group-rotation
```

Matched controls cover groups, finite shapes, orthogonal/skew/unwrapped
cells and full/linear rigid rotations. Separate audits retain the source
unit-dependent rank decisions. Independent NumPy solves and closed rigid
identities check velocities and energy. Point, sphere and body trajectories
in NVE, NVT, NPT and Langevin retain all mode and energy measurements
exactly after checkpoint continuation.
