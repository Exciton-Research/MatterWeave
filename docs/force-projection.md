# Line and plane force projection

`ForceProjection` keeps each selected owner's preceding force along a
line or in its perpendicular plane:

```python
from matterweave import ForceProjection, UniformField, evaluate

terms = (pair_model, UniformField(force=(.001, -.002, 0.)),
         ForceProjection((1., 2., -3.), mode='plane'),
         UniformField(force=(.002, .001, -.001)))
result = evaluate(state, terms, virial=True)
```

mode='line' keeps the component along direction; mode='plane' removes it.
Direction is a finite nonzero three-vector and need not be normalized.
The operation changes only preceding forces. A later force, including
the last drive above, remains unprojected. Intrinsic torques are intact.

## Direction ratios, groups and diagnostics

For original force F and raw direction d,

    line_force = d * (F dot d) / (d dot d)
    plane_force = F - line_force

Native retains exact fractions of the stored inputs through the dot
product, squared direction, division and subtraction, then rounds each
final component. This avoids requiring squared direction lengths or dot
products to fit and retains tiny plane-force residuals near parallel
alignment. It also preserves a finite component arising from a direction
ratio too small to store as a normalized floating component. Multiplying
direction by a common exact scale or changing its sign leaves the
mathematical projection unchanged; rounding the input direction itself
can alter its ratios. All requested final components must fit.

particles=None selects all owners; explicit distinct IDs must exist.
Point, sphere, body and mixed States are supported. Selected forces are
processed in State order, without changing position, velocity, spin,
charge, contact history, radius, energy or virial metadata. The direction
is fixed in the world frame, including under cell motion. No region or
variable direction is inferred. max_atoms defaults to 1000000, bounding
full arrays and constructor iterators; max_operations defaults to
20000000 and allows eighteen projection operations per selected owner.
Invalid direction, IDs, shapes and limits raise ValueError.

For supplied force arrays, use

```python
from matterweave import project_forces

response = project_forces(state, original_forces, (1., 2., -3.), mode='line')
# Equivalent: ForceProjection((1.,2.,-3.)).apply(state, original_forces)
```

Arrays require one finite three-component vector per State owner. Omitted
forces in model.apply(state) means zeros. ForceProjectionResponse records
full-order forces, active IDs, original_force, resulting_force,
force_change, mechanical_power_change, raw direction and mode. Totals
refer to selected owners. Mechanical power change is
sum((new_force-old_force) dot velocity), and can have either sign.
Explicit extensive diagnostics retain exact sums/products through
cancellation and raise ValueError if a requested field cannot fit.
Integration does not implicitly request those totals or powers.

## Motion, ordering and pressure

Projection acts on force, rather than on existing positions or velocities.
An initial velocity outside the allowed line/plane remains present. Motion
stays in the chosen subspace only when initial velocity and every later
force or thermostat also respect it. This force operation does not remove
kinetic degrees of freedom or install a positional constraint. Zero
projected force does not stop a moving owner.

The registered run-file style is force_projection. An ordered list of
potentials retains placement and repeated modifiers. Direct array primary
pair/bond kernels join the same native sequence before modifiers, as for
[force replacement](force-override.md). Existing energy and upper/lower
virial are retained, matching the source fixes, with no new scalar
potential or cell moment. Projected forces are not generally gradients
with respect to unrestricted coordinates. One final fixed line/plane projector supports
[static subspace minimization](projected-minimization.md). Multiple or
nonfinal force modifiers and simultaneous distance constraints remain
unsupported in that minimization path.

Point, sphere, body and mixed NVE/NVT/NPT/Langevin runs embed the original
direction, mode, group, model order and cached integration force in
checkpoints. Source JSON may be deleted after loading, including staged
protocols. Native continuation reproduces force, motion, spin/orientation
and pressure exactly. Driven/projected-force trajectories report no
conservative extended energy. No thermostat or timestep adaptation is
installed by the modifier.

The [example input](../examples/force_projection.json) projects preceding
forces into a plane, then adds a final drive:

```sh
PYTHONPATH=. python3 examples/force_projection.py
PYTHONPATH=. python3 -m matterweave --input examples/force_projection.json \
  --backend numpy --pressure --checkpoint projected.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [lineforce manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_lineforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_lineforce.cpp)
- [planeforce manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_planeforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_planeforce.cpp)
- Benchmark pre-projection samples use
  [store/force](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_store_force.rst) and its
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_store_force.cpp).

Native follows fixed directions, selected groups, component projection
and force-stage ordering. Source normalizes direction with a bare squared
length and forms a floating dot product before updating components;
native ratios avoid those intermediate range/rounding losses. Input/
work bounds, explicit totals and power diagnostics, and embedded
continuation are native additions. Accelerated variants, RESPA and
general source minimization were not executed in the dynamics archive;
static conservative cases have a separate linked archive.

The [archive](../benchmarks/results/force-projection/README.md) retains
matched energy, retained base virial, pre-projection selected totals,
forces and center trajectories; seven separate arithmetic audits;
100-digit projection/work checks; closed projected acceleration and
complement/scale checks; and thirty-two exact native mode/shape/ensemble
continuations. Source center-motion controls do not claim equal body
orientation trajectories between distinct rotation integrators.
