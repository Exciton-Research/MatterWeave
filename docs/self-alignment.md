# Active intrinsic self-alignment

SelfAlignment applies the intrinsic torque tau = magnitude*(e cross v)
to selected finite particles. Positive magnitude turns the orientation
toward velocity; negative magnitude reverses that tendency. No center
force, potential energy, force virial or direct velocity rescaling is added.

```python
from matterweave import SelfAlignment

align = SelfAlignment(.01, mode='quat', direction=(1., 0., 0.))
```

The native default mode is quat. Its nonzero direction is defined in body
coordinates, normalized in the torque calculation and rotated with each
body's quaternion. The default direction is its x axis. Selected owners
must have finite ellipsoid semiaxes and a stored quaternion. Equal semiaxes
describe an oriented spherical body. A radius/omega-only sphere has no
stored orientation and cannot use this mode.

mode='dipole' accepts explicit (type, dx, dy, dz) dipoles. Vectors are not
normalized. dipole_frame='world' keeps those vectors fixed in laboratory
coordinates and accepts finite spheres or bodies. This produces the
specified torque but does not evolve the supplied direction when the
sphere spins. For an orientation that turns with a particle, use quat mode
or native dipole_frame='body' with ellipsoid/spherical-body quaternions.
The body-frame option rotates the unnormalized vector, preserving its
magnitude. Native models do not create a new per-owner evolving mu field.
Source comparisons of dipole mode explicitly retain fixed world mu;
they do not claim source update-dipole integrator compatibility.

particles selects explicit owner IDs, or None follows all current owners.
Mixed systems must select finite owners; point particles cannot carry
intrinsic alignment torque. A native region intersects this selection at
current primary coordinates and absolute step. max_atoms defaults to one
million and bounds owners, IDs and dipole rows. Source has no corresponding
region option; native region/protocol checks are separate.

## Arithmetic and phase

Velocity has its physical magnitude: this law does not normalize v, apply
a speed threshold or replace it with momentum. Zero velocity or parallel
e/v yields zero torque. For quaternion mode, the raw input direction stays
embedded in the model. Scaled normalization accepts every finite nonzero
input direction, including values rejected by the source's raw-norm
1e-14 guard.

Each rotated cross product combines all dimensional products and their
cancellation as exact fractions before its final floating-point rounding.
A rotated orientation or unscaled cross product need not fit when the
final torque fits. Requested torques and diagnostics must remain finite.
This protects the torque law; a separate overflowing kinetic energy still
makes a dynamical state invalid.

The torque is evaluated in the usual force phase, using the current
integration velocity after the first center half kick and the drifted
orientation. The normal rotational integrator applies its two torque
half kicks. Complete checkpoints retain the cached velocity-dependent
force/torque phase. Snapshot evaluate, total_torque and mechanical_power
use the supplied current state. mechanical_power returns signed intrinsic
work rate sum(tau dot omega); bodies use their world angular momentum,
orientation and principal inertia. No accumulated work ledger is inferred.

This driven model rejects energy minimization and disables conserved
extended-energy reporting. Physical kinetic/potential energies and pressure
remain available. Intrinsic torque contributes no center force moment;
pressure retains the package's translational kinetic/interaction terms.
Existing torque overrides and external drives compose in model order.

## Inputs and continuation

```json
{"potentials": [{"style": "self_alignment", "magnitude": 0.01,
                 "mode": "quat", "direction": [1, 0, 0]}]}
```

All fields, type dipoles, raw direction, regions and absolute-step offsets
are embedded in the native specification. Mode, dipole_frame, particles,
region, max_atoms and step_offset follow the conventions above. Neither
restart nor later protocol stages reopen the original input.

See the [input](../examples/self_alignment.json) and
[runner](../examples/self_alignment.py), combining body propulsion, springs
and alignment. Native sphere/body/mixed dynamics work over NVE, NVT,
Langevin and all pressure modes, with supported center-distance constraints,
dynamic charges and active MDR contact. A moving-region body protocol
retains its absolute clock through a non-aligned stage boundary and a
timestep change. Region membership is checked at the model's force phase.

## Source and independent validation

At revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_align_self.rst) and
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_align_self.cpp), including their
explicit torque storage, raw cross products and quaternion normalization.
The unchanged source reference enables BROWNIAN, ASPHERE and DIPOLE.

[Raw benchmark evidence](../benchmarks/results/self-alignment/README.md)
records 240 source controls and 1320 force states. Native torques are
compared at the actual source coordinates, velocities and quaternions,
covering static/rotating sphere, body and mixed configurations, selections,
signed/zero magnitudes, direction scales and orthogonal/skew cells. These
are force-law comparisons on source states; source and native rotor
integration paths are not asserted to be identical.

Forty-eight independent controls include closed constant-world-torque
sphere solutions and 100-digit nonlinear planar-body recurrences. Another
62 native controls include combined propulsion over every available
shape/mode/ensemble combination, three constrained body baths, active MDR,
charge propagation and a deleted-input absolute-region protocol. All 62
full checkpoints continue exactly. Three separate actual source audits
cover an overflowing raw cross product, overflowing parallel terms that
cancel, and overflowing raw quaternion-direction normalization. Native
retains finite torque in all three without altering source output.
