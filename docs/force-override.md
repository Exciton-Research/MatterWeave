# Per-particle force replacement

`ForceOverride` replaces selected Cartesian force components accumulated
by preceding native terms. None preserves a component and zero erases it:

```python
from matterweave import ForceOverride, UniformField, evaluate

terms = (pair_model,
         UniformField(acceleration=(0., 0., -1.)),
         ForceOverride((None, 0., 'drive*(1+.01*s)-.01*vz'),
                       parameters=(('drive', .01),)),
         UniformField(force=(.002, .001, -.001)))
result = evaluate(state, terms, virial=True)
```

The x force is preserved, y is first zeroed, and z is replaced by a step/
velocity field. The last force is added afterward without replacement.
All particle shapes are supported, including points and mixed point/body
systems. Intrinsic torques are unchanged.

## Fields, selection and diagnostics

force contains exactly three entries, each None, a finite number or a
bounded expression. Use JSON null for None. Expressions and named
parameters use the [torque-field expression inputs](torque-fields.md):
global step s; primary x/y/z and supplied unwrapped xu/yu/zu; vx/vy/vz;
id/type/mass/q. Radius, angular velocity and rc are not defined inputs.
Selected fields are evaluated on each force evaluation, including the
intermediate velocity stage of velocity Verlet. No field is evaluated
outside current active selection.

particles=None selects all owners; explicit distinct IDs must exist.
Optional region intersects the IDs using current primary positions and
State.step, including moving regions. The operation does not change
positions, velocities, spin, charges, contact histories or particle radii.

For explicitly supplied full-State-order forces, use

```python
response = ForceOverride((None, 0., -.01)).apply(state, original_forces)
print(response.forces, response.original_force)
```

Omitted original_forces means zeros. Otherwise exactly one finite
three-component vector per owner is required. ForceOverrideResponse records
full-order output forces, active IDs, original_force, resulting_force,
force_change and mechanical_power_change. Totals concern active owners
and include preserved components. original_force follows the source fix's
reported pre-replacement group vector, including region membership.
Mechanical power change is sum((new_force-old_force) dot velocity).
Positive values add translational power.

Diagnostics retain exact products and sums through cancellation before
rounding, including cancellation of intermediate overflowing sums. Each
requested field must fit; otherwise apply raises ValueError. Native
integration does not implicitly request extensive diagnostics and only
requires its actual per-owner forces to fit. max_atoms defaults to
1000000, bounds full arrays and constructor iterators, and max_operations
defaults to 10000000, bounding three component operations plus expression
instructions per active owner. Invalid inputs, IDs, limits and field
syntax raise ValueError.

## Ordering, pressure and integration

The registered run-file style is force_override. The list form of
potentials preserves explicit order and repeated styles. Native CLI and
protocol kernel selection keep a sequence containing modifiers together.
Direct array calls that supply model/bonds/angles/dihedrals separately
also place those contributions before the modifiers in the same native
sequence. Optional array callback forces are added after that sequence.
Callbacks must supply virial components even when pressure=False for a
velocity-dependent sequence, so the cached integration virial can support
later pressure-enabled continuation.

The modifier changes force arrays and retains existing energy, upper/
lower virial, intrinsic torque, charge and contact/radius metadata. It
adds no scalar potential energy or virial, matching source setforce.
Retained base pair stress can therefore remain nonzero when selected
particle forces are zero. The resulting force is not generally the
energy gradient. Constant zero/None overrides with fixed IDs can be used as one final
[static minimization projector](projected-minimization.md). General
nonzero/expression/region overrides remain invalid for energy minimization.
Magnetic setforce/spin is a separate source style and is not represented.

Point, sphere, body and mixed NVE/NVT/NPT/Langevin trajectories retain
model order, field expressions, parameters, selection and regions in
checkpoints. Saved force and virial include the intermediate integration
stage, which matters for velocity-dependent expressions. Reloading after
source JSON deletion and staged protocols are supported. A checkpoint
saved without pressure can later resume with pressure enabled. Driven/
dissipative sequences report no conservative extended energy. No implicit
thermostat, event scheduler or timestep adaptation is installed.

Zero force preserves preexisting velocity; it does not stop a moving
particle. An initially resting particle remains fixed only if all its
force components are zeroed and no later force, thermostat or constraint
moves it. Per-particle [torque replacement](torque-override.md) controls
intrinsic rotation separately.

The [example input](../examples/force_override.json) combines shifted LJ,
a moving region, partial replacement, a velocity field and a later force:

```sh
PYTHONPATH=. python3 examples/force_override.py
PYTHONPATH=. python3 -m matterweave --input examples/force_override.json \
  --backend numpy --pressure --checkpoint override.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [setforce manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_setforce.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_setforce.cpp)
- [Verlet integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve.cpp)

Native follows replacement, NULL-preservation, equal/particle expressions,
regions, later additive forces and original-force vector semantics.
Source evaluates group variables before its region test; native evaluates
active owners only. Exact extensive diagnostics, power reporting, work/
input bounds and embedded restart are native extensions. Accelerated
variants, RESPA and magnetic precession replacement were not executed.

The [archive](../benchmarks/results/force-override/README.md) retains
matched energy, unchanged base virial, force, original totals, center
positions and velocities; separate selection/arithmetic/minimization
scope audits; 100-digit discrete motion and power formulas; closed free/
resting motion and harmonic convergence; and sixteen exact native shape/
ensemble continuations. Source center-motion checks do not claim equal
body orientation trajectories between distinct rotation integrators.
