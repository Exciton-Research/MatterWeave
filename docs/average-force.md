# Group force averaging

`AverageForce` replaces selected force components by their group arithmetic
mean plus a common offset. None preserves each owner's component; zero
averages it without adding an offset:

```python
from matterweave import AverageForce, UniformField, evaluate

terms = (pair_model, UniformField(force=(.001, -.002, 0.)),
         AverageForce((0., None, 'drive*(1+.01*s)+.001*lx'),
                      parameters=(('drive', .01),)),
         UniformField(force=(.002, .001, -.001)))
result = evaluate(state, terms, virial=True)
```

On active axes, all selected owners receive the same force. An equal
force gives different accelerations to unequal masses. The operation
does not itself constrain relative positions or rigidly bind a group.
The final drive above is added after averaging and is not averaged.

## Equal offsets and selection

force contains three None, finite numeric or equal-expression components.
Use JSON null for None. Offset expressions support global step s, named
finite parameters and current-cell lx/ly/lz/volume. They are evaluated
once per nonempty selected group, rather than per owner. Particle
coordinates, velocity, mass, charge, radius and rc are not offset inputs.
A geometry expression requires a cell; only requested geometry inputs
are formed, and requested volume must be representable. An empty active
group returns unchanged forces without evaluating its equal expressions.

particles=None selects all owners. Explicit distinct IDs must exist.
Optional region intersects them using current primary positions and
State.step, including moving regions. The mean and count concern this
intersection, rather than the entire ID group. Point, sphere, ellipsoid
and mixed States are supported. Intrinsic torques, positions, velocities,
spin, charges and contact/radius metadata remain unchanged.

For supplied full-State-order forces, use

```python
response = AverageForce((0., None, -.01)).apply(state, original_forces)
print(response.forces, response.original_force, response.mean_force)
```

Omitted original_forces means zeros. Otherwise exactly one finite
three-component vector per owner is required. AverageForceResponse records
full-order arrays, selected IDs, original_force, mean_force, applied
offsets, resulting_force, force_change and mechanical_power_change. The
source fix's reported vector corresponds to original_force: the selected
pre-averaging sum across all axes, including axes marked None.

Arithmetic means and addition of offsets use exact fractions of stored
inputs before each final component is rounded. The diagnostic mean_force
is a rounded display value; adding a nearly cancelling offset to that
displayed value can lose a residual retained in the actual forces. The
force calculation also avoids requiring an intermediate total to fit
before division by the selected count.

Explicit extensive diagnostics retain exact sums and products through
cancellation. An unrepresentable requested diagnostic raises ValueError.
Native integration does not implicitly request extensive totals and can
use finite averaged forces when their total cannot fit. Empty groups have
zero means/totals/work and offsets=(None,None,None). max_atoms defaults
to 1000000 and bounds full arrays and constructor iterators;
max_operations defaults to 10000000, bounding three operations per active
owner plus equal-expression instructions. Invalid values, IDs, field
syntax, parameter rows and work limits raise ValueError.

## Power, ordering and continuation

Mechanical power change is sum((new_force-old_force) dot velocity).
Redistribution can add or remove power even with zero offsets. Averaging
without offsets preserves ideal group force, while final component
rounding can change the stored total slightly. A uniform offset adds
count*offset to the ideal total on its active axis. This is an arithmetic
force average, without mass weighting or a common-acceleration rule.

The registered run-file style is average_force. Use the list form of
potentials for explicit order and repeated styles. Direct array primary
pair/bond kernels join the same ordered native sequence when a modifier
is present, as for [force replacement](force-override.md). Existing
energy, upper/lower virial and torque are retained. No new potential
energy or cell moment is added, matching source aveforce. The resulting
forces are not generally unrestricted energy gradients. Constant zero/None offsets with fixed IDs support one final
[static minimization projector](projected-minimization.md), translating
selected owners together. General nonzero/expression/region offsets remain
invalid for energy minimization. It installs no thermostat or time scheduler.

Point, sphere, body and mixed NVE/NVT/NPT/Langevin runs retain ordered
models, offsets, parameters, selected IDs, regions and cached integration
forces in checkpoints. Current-cell geometry offsets follow a barostat's
cell. Source JSON may be deleted after loading, including staged protocols.
Driven/redistributed-force trajectories report no conservative extended
energy. Native checkpoint continuation is exact, including spin and body
orientation. Source center-motion controls do not claim equal orientation
trajectories between distinct rotation integrators.

The [example input](../examples/average_force.json) combines a moving
region, preserved axes, equal offsets and a later drive:

```sh
PYTHONPATH=. python3 examples/average_force.py
PYTHONPATH=. python3 -m matterweave --input examples/average_force.json \
  --backend numpy --pressure --checkpoint average.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [aveforce manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_aveforce.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_aveforce.cpp)
- [Verlet integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve.cpp)

Native follows arithmetic averaging, NULL-preservation, group/region
intersection, equal offsets, empty-group early return and original-force
vector semantics. It retains exact means and offset cancellation instead
of source intermediate sum/division rounding. Bounded native expression inputs, work diagnostics and embedded
continuation are native choices. Accelerated variants, RESPA and general nonzero-offset source minimization were not
executed. Static conservative cases have a separate linked archive.

The [archive](../benchmarks/results/average-force/README.md) retains
matched energy, base virial, original totals, forces and center motion;
three separate arithmetic audits; 100-digit mean/offset/power checks;
closed unequal-mass motion, force redistribution and offset-total checks;
and sixteen exact native shape/ensemble continuations.
