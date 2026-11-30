# Collective group-torque drive

GroupTorqueDrive distributes a requested total torque as forces on the
centers of a selected group, following source fix addtorque/group:

```python
from matterweave import GroupTorqueDrive

drive = GroupTorqueDrive((.07, -.04, .02), particles=(0, 1, 2, 3))
scheduled = GroupTorqueDrive(('A*sin(.02*s)', 0., '.02+.0001*s'),
                             parameters=(('A', .07),))
```

Components accept finite numbers or scalar expressions in the absolute
step s and named parameters. They have torque units. particles selects
distinct persistent particle IDs; None follows all owners. The group
uses unwrapped center coordinates, mass-center orbital inertia and orbital
angular momentum. Finite sphere/body intrinsic spin is excluded from
this collective drive. The existing [IntrinsicTorque](intrinsic-torque.md)
applies per-particle spin torque.

## Rigid acceleration field

For levers r_i about the selected mass center, inertia I, orbital angular
momentum L and requested torque T, the field is

```text
omega = I^+ L
F_centripetal_i = m_i * omega cross (omega cross r_i)
T_centripetal = sum(r_i cross F_centripetal_i)
alpha = I^+ (T-T_centripetal)
F_i = m_i * alpha cross r_i + F_centripetal_i
```

The resulting net force is zero up to final rounding. A full-rank group
receives total added torque T. The centripetal term remains active at
zero requested torque when the group already rotates. The correction
also supplies the Euler gyroscopic term for anisotropic group inertia.
Existing internal velocities and other forces remain part of the MD;
[RATTLE](finite-constraints.md) supplies explicit distance constraints when needed.

Scaled principal axes define the pseudoinverse. eigen_tolerance defaults
to 1e-12 and discards principal moments below that fraction of the largest
moment. Unreachable torque components are projected. A collinear group
retains its two transverse rotational directions; a singleton or empty
group receives zero force. The response reports the rank and torque
residual so this projection is visible. max_atoms defaults to one million.

response(state_or_frame) returns GroupTorqueResponse with center,
requested_torque, applied_torque, residual_torque, angular_velocity,
angular_acceleration, forces, rank and instantaneous power sum(F_i.v_i).
For exact rigid velocity, power equals T.omega in retained directions.
Public group_torque analysis remains available separately.

## Energy, pressure and integration phase

This is a velocity-dependent driven force field. Native reports zero
potential energy and suppresses conserved extended-energy output. The
source's optional fictitious -sum(x_i.F_i) diagnostic is not a
conservative energy and is excluded here. Native minimization rejects
this dynamics-only model. Source permits its separate fictitious-energy
minimization convention.

virial_mode='none' matches source global-pressure exclusion.
virial_mode='position' includes the full unwrapped position-force moment,
including lower components, for mechanical pressure diagnostics.

Velocity-Verlet evaluates the force at its existing kick/drift phase.
The emitted frame retains that force, while response(frame) computes a
fresh instantaneous response at the frame's completed velocity. These
can differ by a timestep-sized amount for a velocity-dependent field.
Checkpoints retain the cached forces and virial together with the group
definition, torque expressions and parameters, preserving that phase
exactly. Point, sphere and body NVE/NVT/Langevin/pressure paths share the
same center drive. Style group_torque_drive serializes it in JSON.

The [input](../examples/group_torque.json) and
[Python runner](../examples/group_torque.py) drive a rotating rectangle:

```sh
PYTHONPATH=. python3 examples/group_torque.py
PYTHONPATH=. python3 -m matterweave --input examples/group_torque.json \
  --backend numpy --pressure --checkpoint torque.npz
```

## Source and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [group-torque manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_addtorque_group.rst),
[force implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_addtorque_group.cpp) and
[group inertia/angular solve](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp).
Comparisons use consistent reduced units, where the source mass/velocity
energy conversion is one.

The source uses direct inversion above a determinant threshold and a
Jacobi solve with a relative 1e-6 moment cutoff otherwise. Native always
uses the scaled principal-axis solve with explicit eigen_tolerance.
Well-conditioned and exactly singular groups are compared directly;
near-singular threshold behavior follows the chosen native tolerance.

The [archive](../benchmarks/results/group-torque/README.md) retains 360 matched
source trajectories, 21960 frames, 96 independent diagonal-inertia Euler
calculations and 385 exact continuations,
including centripetal forces, rotated anisotropic groups and projected
singular modes. Additional checks cover translation/boost invariance,
permutation consistency, all nine optional force moments, intrinsic-spin
independence and exact deleted-input continuation across ensemble changes.
