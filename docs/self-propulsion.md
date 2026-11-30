# Active self-propulsion forces

SelfPropulsion adds center forces driven by velocity, explicit dipole
vectors or a rigid body's orientation. It does not add intrinsic torque
or a potential energy:

```python
from matterweave import SelfPropulsion

active = SelfPropulsion(.02, mode='velocity')
body_drive = SelfPropulsion(.02, mode='quat', direction=(1., 2., -3.))
```

The signed magnitude can propel or oppose a direction. particles selects
owner IDs, or None follows all current owners. An optional native region
intersects that selection using current primary coordinates and the
absolute step. max_atoms bounds current owners, selected IDs and supplied
dipole rows; its default is one million.

## Directions and numerical conventions

For mode='velocity', F = magnitude*v/|v| when speed is strictly greater
than speed_threshold; otherwise F is zero. The default threshold is 1e-7,
matching the source squared-speed cutoff of 1e-14 in ordinary arithmetic.
speed_threshold=0 enables every nonzero finite velocity. A zero velocity
has no selected direction and receives no active force. This model can
act on points, spheres, bodies or mixed systems.

For mode='dipole', dipoles supplies (type, dx, dy, dz) rows. These vectors
are not normalized: their magnitudes multiply the active force, following
the source's explicit dipole convention. Each selected type must have a
row; zero moments are allowed. The default dipole_frame='world' keeps these
supplied vectors fixed in laboratory coordinates on all particle shapes.
Native dipole_frame='body' instead rotates the supplied vector with each
selected finite body's quaternion. This uses the same body-to-space
convention as native permanent-dipole interactions; it requires ellipsoid
semiaxes/quaternions. Per-type vectors are model inputs, not independently
evolving per-owner dipole attributes. A source fix or dipole integrator
that changes its mu attributes is outside this fixed-vector comparison.

For mode='quat', direction defaults to the body x axis. Its three finite
components specify a nonzero body direction, normalized within the force
calculation, then rotated into space by the selected body's quaternion.
Every selected owner must be a finite ellipsoid. Equal semiaxes describe
a spherical body with a stored orientation; the radius/omega-only sphere
representation has no quaternion and is not accepted for this mode.
Mixed states can select only their finite bodies.

Direction normalization scales by the largest component and uses a scaled
norm. Dimensional force products and rotations are combined before their
final rounding, retaining finite forces despite intermediate squared-norm
overflow or underflow. The raw direction remains embedded in the model,
so even a direction component below floating range after normalization
can contribute to a representable force after magnitude multiplication.
Any finite nonzero body direction is accepted; source additionally rejects
raw direction norms below 1e-14. Required forces and requested diagnostics
must remain finite. These arithmetic guards do not make an overflowing
kinetic energy into a valid dynamical state.

## Force phase, power and pressure

The force is evaluated in the normal force phase. Velocity mode therefore
uses the current integration velocity, including the first Verlet half
kick, rather than a new force reconstructed from a completed frame's
final velocity. Complete checkpoints preserve that cached force phase.
Snapshot evaluate/total_force/mechanical_power use the supplied current
state; mechanical_power returns the signed sum v dot F. No accumulated
work or heat ledger is inferred.

virial_mode='auto' resolves to none for velocity mode and position for
dipole/quat modes, matching source defaults. Explicit none or position
can override it. Position mode reports the complete force moment r outer F
about the native origin, with unwrapped coordinates and both upper and
lower shear components. Source fix propel/self instead stores F_x*r_y,
F_x*r_z and F_y*r_z in its three off-diagonal slots. Native retains its
established r_x*F_y, r_x*F_z, r_y*F_z convention; diagonal moments agree.
The benchmark converts only these explicitly measured active shear moments
before comparing full source/native pressure tensors. It also retains
raw source tensors and every conversion amount.

These externally driven systems have no conserved native extended energy.
Energy minimization is rejected. Physical kinetic/potential energy and
pressure remain available. Intrinsic spin and orientation evolve under
their existing integrators; a center drive adds no direct spin torque.
Native pressure still includes its usual translational kinetic tensor.
Interpret active force moments in the context of the intended boundary
and pressure definition, as discussed by the source manual.

## Run files and continuation

```json
{"potentials": [{"style": "self_propulsion", "magnitude": 0.02,
                 "mode": "velocity", "virial_mode": "position"}]}
```

[Example input](../examples/self_propulsion.json) and
[trajectory runner](../examples/self_propulsion.py) exercise spring forces
and active propulsion together. All parameters, per-type vectors, regions
and absolute-step offsets are embedded in native run specifications and
checkpoints. Restart does not reopen the original input. A new protocol
stage retains the existing package stage initialization and force-cache
rules; moving-region clocks remain absolute even when the timestep changes.
Point, sphere, body and mixed dynamics work over NVE, NVT, Langevin and
all native pressure modes. Fixed-distance constraints, charge propagation
and active MDR contact retain their existing physical checkpoint phases.

## References and validation

At source revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_propel_self.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_propel_self.cpp) and
[KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_propel_self_kokkos.cpp).
The base reference is built without source edits with BROWNIAN, ASPHERE
and DIPOLE enabled. The KOKKOS implementation shares the raw squared-speed
normalization and was inspected but not executed. There is no source
stochastic Brownian-integrator compatibility claim for this center force.

[Results and raw files](../benchmarks/results/self-propulsion/README.md)
record 336 matched source controls and 3024 frames over all four particle
shapes, selections, signed/zero drives, force-moment settings, orthogonal/
skew cells and two timesteps. Velocity and quaternion modes use matching
native/source center integrators. Matched quaternion controls have fixed
orientations; native rotating-body controls are checked separately. Source
dipole controls use fixed per-owner world vectors corresponding to the
explicit native type rows.

Sixty independent checks include 36 100-digit direction/power calculations
across the floating range and 24 closed accelerated-flight solutions.
A further 102 native controls cover all available shape/mode/ensemble
combinations, constraints, dynamic charge, active MDR and a deleted-input
moving-region protocol checked against an absolute-clock scalar oracle.
All 438 checkpoints continue exactly. Two separate actual source audits
retain finite input vectors whose raw squared norms overflow: source
returns zero active force, while native retains the intended direction.
