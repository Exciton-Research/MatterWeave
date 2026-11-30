# Ordered Cundall dynamics

Place `CundallDamping` in the native potential sequence to modify all forces
and torques accumulated before it. Contributions after it are added without
that correction:

```python
from matterweave import CundallDamping, UniformField, IntrinsicTorque, velocity_verlet

terms = (pair_model,
         UniformField(acceleration=(0., 0., -1.)),
         IntrinsicTorque((0., 0., .01)),
         CundallDamping(.8, .5, scale='1+.1*radius'),
         UniformField(force=(.001, 0., 0.)))
frames = velocity_verlet(sphere_state, terms, dt=.0001, steps=100)
```

Here the pair, gravity and torque terms are damped; the last external
force is added afterward. A modifier at the start operates on zero arrays
and leaves later terms unchanged. Multiple modifiers act successively.
Calling model.evaluate(state) alone likewise starts with zero arrays.
Use the [snapshot API](cundall-damping.md) to correct supplied arrays and
request ideal/measured power instead.

## Ordered run files and force evaluation

The style is cundall_damping. Use the list form of potentials when order
matters; it also allows repeated styles. The
[example input](../examples/cundall_dynamics.json) includes shifted LJ,
constant force and torque, particle-dependent Cundall damping, then an
undamped final force. gamma_linear/gamma_angular default to .8. Selection,
type scales, expressions, bounds and sign conventions match the snapshot
API. Signed coefficients and scales are permitted. Only sphere States
are supported, and native energy minimization is rejected.

Native evaluate accumulates terms in the written order. A Cundall modifier
changes only force and torque arrays. Existing energy, virial components,
lower virial, charges, contact memory and updated radii are retained.
It contributes no new potential energy or virial. This follows the source
fix's pressure convention; the modified forces are not the gradient of
the retained energy. The CLI and staged protocol keep the complete ordered
sequence together when choosing array force kernels. Without modifiers,
the existing kernel selection is unchanged.

Contact models receive their original ordered memory index and the actual
contact timestep. Their tangential/rolling/twisting memory advances once;
Cundall damping does not reevaluate a contact. MDR particle preparation
and updated radius metadata also remain intact, and scale expressions see
the prepared radius. Diagnostics are not implicitly evaluated during
integration: finite forces can be used even if a requested extensive power
would exceed the floating range. Explicit apply still requires every
field in its returned response to be representable.

## Integration and continuation

Sphere NVE, NVT, NPT and Langevin runs use the existing force-evaluation
schedule. Velocity and spin used by a completed step's cached force are
those at its intermediate force stage. A fresh endpoint evaluation can
therefore differ from the force retained for the next half kick. The
existing sphere checkpoint stores that force and torque; Cundall style,
coefficients, particle/type scales, parameters and their exact position
in the sequence are embedded. Source JSON is not needed after loading.
Contact spring histories and MDR radius memory retain their original
model ownership. Dissipative trajectories report no conservative extended
energy. No additional thermostat, adaptive timestep or event scheduler
is installed by the damping model.

```sh
PYTHONPATH=. python3 examples/cundall_dynamics.py
PYTHONPATH=. python3 -m matterweave --input examples/cundall_dynamics.json \
  --backend numpy --pressure --checkpoint cundall.npz
```

## References and validation

The [Cundall definitions](cundall-damping.md#source-references-and-validation)
reference the manual and implementation at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The [native integration archive](../benchmarks/results/cundall-dynamics/README.md)
adds source controls for explicitly ordered forces, independent work and
motion checks, twelve exact scaling/ensemble continuations and two exact
contact-memory continuations. Unit tests also cover JSON forms, native
kernel order, preserved energy/virial, multiple modifiers and deleted-source
staged continuation. Accelerated variants, RESPA and damped minimizers were
not executed. The native sequence allows explicit interleaving of any terms;
source pair forces precede its POST_FORCE fixes, so source comparisons use
that same ordering.
