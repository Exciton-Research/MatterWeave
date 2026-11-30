# Per-particle torque replacement

`TorqueOverride` replaces selected space-frame torque components already
accumulated by preceding native terms. None preserves a component, while
zero erases it:

```python
from matterweave import TorqueOverride, IntrinsicTorque, evaluate

terms = (pair_model,
         IntrinsicTorque((.01, .02, .03)),
         TorqueOverride((None, 0., 'drive*(1+.01*s)'),
                        parameters=(('drive', .01),)),
         IntrinsicTorque((0., .001, 0.)))
result = evaluate(state, terms)
```

The x torque is retained, the y torque is first set to zero and then
receives the last .001 contribution, and the z torque is replaced by the
step-dependent field. Torque is intrinsic per-owner torque, rather than a
collective force couple. Translations and forces are unaffected.

## Fields, selection and explicit diagnostics

Torque has exactly three entries, each None, a finite number or a bounded
expression. Use JSON null for None. Expressions and named parameters use
the [torque field](torque-fields.md) inputs: global step s; primary
x/y/z and supplied unwrapped xu/yu/zu; vx/vy/vz; id/type/mass/q. They
are evaluated only for active owners. Radius, angular velocity and rc
are not defined expression inputs. Inputs, syntax, parameters and work
are validated before a run.

particles=None selects all owners. Explicit distinct IDs must exist.
Optional region intersects that selection using current primary positions
and State.step, including moving regions. Selected spheres and ellipsoids
can receive torque. Mixed point slots may be unselected or receive zero;
a nonzero intrinsic torque on a point is rejected. Point-only no-op
sequences preserve absent spin arrays.

For supplied torque arrays, use

```python
response = TorqueOverride((None, 0., -.01)).apply(state, original_torques)
print(response.torques, response.original_torque)
```

Omitted original_torques means zero arrays. Otherwise exactly one finite
three-component vector is required per State owner. A point slot cannot
carry a nonzero incoming intrinsic torque. The result retains full State
order and records active IDs, their original and resulting summed torques,
measured torque_change and mechanical_power_change. The source fix's
global vector is the original selected total, including components marked
None and restricted to current region membership. Native response totals
follow that same definition. Mechanical power change is

    sum((new_torque - old_torque) dot space_angular_velocity)

Positive values add rotational power. Power uses sphere angular velocities
or ellipsoid space angular velocities derived from orientation, angular
momentum and inertia. Products and sums remain exact until each diagnostic
is rounded, retaining cancellation between large terms. Every requested
response field must fit; unrepresentable diagnostics raise ValueError.
Native integration does not implicitly request those diagnostics, so a
finite per-owner torque remains usable if an extensive diagnostic cannot
fit. max_atoms defaults to 1000000 and bounds full arrays and constructor
iterators. max_operations defaults to 10000000 and bounds three component
operations plus expression instructions per active owner.

## Ordered dynamics and continuation

The registered run-file style is torque_override. Use the ordered list
form to place it between other torque terms or use multiple overrides.
The native force sequence and [Cundall processing](cundall-dynamics.md)
preserve the written order. Base energy, upper/lower virial, forces,
charges, contact memory and updated radii remain unchanged. No new scalar
potential energy, cell moment or pressure contribution is added. The
modified torques are not energy derivatives; native energy-gradient
minimization is rejected.

Sphere, ellipsoid and mixed-particle NVE/NVT/NPT/Langevin trajectories
retain the complete model order, replacement fields, region definitions,
parameters and cached intermediate integration torque in checkpoints.
Source JSON can be deleted after loading, including staged protocols.
Dissipative/driven override sequences report no conservative extended
energy. The operation installs no thermostat or random process.

Zero torque alone does not stop existing angular motion. For spheres it
preserves angular velocity; for torque-free ellipsoids it preserves space
angular momentum while orientation and angular velocity may evolve.
Freezing rotation also requires an appropriate initial zero spin and no
later torque contribution.

The [mixed-particle input](../examples/torque_override.json) combines a
moving region, preserved/zero/expression components and a later drive:

```sh
PYTHONPATH=. python3 examples/torque_override.py
PYTHONPATH=. python3 -m matterweave --input examples/torque_override.json \
  --backend numpy --pressure --checkpoint override.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [settorque/atom manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_settorque_atom.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_settorque_atom.cpp)
- [sphere integrator](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_sphere.cpp)
- [asphere integrator](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ASPHERE/fix_nve_asphere.cpp)

Native follows replacement, NULL-preservation, equal/particle expression
semantics, regions, ordered later additions and the original-torque vector.
Source variables are evaluated across the group before its region test;
native evaluates only active owners. Source can store torque on hybrid
point slots, which native rejects. Exact extensive diagnostics, input/work
bounds, power reporting, embedded restart and rejection of energy-gradient
minimization are native choices. Accelerated variants, RESPA, rigid-body
aggregations and damped minimizers were not executed.

The [archive](../benchmarks/results/torque-override/README.md) retains
matched force-stage torques, original totals, positions and sphere spin or
ellipsoid angular momenta; separate source arithmetic/selection audits;
100-digit spin and power checks; closed partial-override/free-spin checks;
and twelve exact shape/ensemble continuations. Quaternion equality with
the source's distinct asphere rotation integrator is not claimed.
