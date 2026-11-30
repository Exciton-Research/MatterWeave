# Velocity assignment and spatial ramps

`set_velocities`, `assign_velocities` and `ramp_velocities` return immutable
State snapshots with selected Cartesian velocities changed. Positions,
cell, IDs, finite-body orientations and world spin remain fixed. All three
functions use the standard library.

```python
from matterweave import set_velocities, assign_velocities, ramp_velocities

state = set_velocities(state, (.2, None, -.1), ids=(0, 2))
state = set_velocities(state, (None, .1, None), add=True)
state = ramp_velocities(state, 'x', (-.1, .2), 'y', (1., 4.))
rows = tuple((v[1], v[0], None) for v in state.velocities)
state = assign_velocities(state, rows)
```

None preserves a component, including with add=True. Addition applies only
supplied components. IDs default to all owners; an empty selection is a
no-op. All fields are materialized from one snapshot before assignment,
matching source variable evaluation before its assignment loop.

Constant assignments optionally accept positive lattice=(sx,sy,sz), which
scales supplied components along their respective axes. Per-owner fields
always use physical units, following the source velocity-variable convention
even when source lattice units are selected. Fields require one
three-component row per owner, including unselected owners; each component
may be None. All rows are validated. No source-script parser is provided.

Ramps assign one component and preserve the other two. Axis names accept
x/y/z or 0/1/2. The clamped linear profile takes velocity and coordinate
endpoint pairs; reversed endpoints are supported and equal coordinate
endpoints are rejected. Lattice spacings scale velocity bounds along the
velocity axis and coordinate bounds along the coordinate axis. The
[streaming-field definitions](velocity-bias.md) describe interpolation and
images. Primary coordinates are used by default; wrapped=False uses
unwrapped positions.

dimension=2 rejects nonzero assigned z and z-directed ramps. Zero explicitly
clears z; None preserves it. Native materialized fields support zero/None z
rows in two dimensions. Source rejects variable z components even when they
would evaluate to zero; planar field controls therefore use NULL for z.

Default max_atoms=1000000 bounds selected owners. Nonfinite values, invalid
groups/options and nonrepresentable results raise ValueError. Addition
uses compensated sums. Ramp interpolation weights its endpoints instead
of requiring their difference to be representable.

These functions prepare snapshots. They retain constraint and contact
history metadata and do not install repeated velocity constraints during
integration. The caller controls consistency with subsequent dynamics.
The [example](../examples/velocity_assignment.py) accepts an optional native
JSON input and set/ramp/add options.

## Source conventions and validation

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst)
and [Velocity::set/ramp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp).
There are no separate accelerator command variants. Native defaults to
physical units; source defaults to lattice units. Controls specify units.

```sh
PYTHONPATH=. python3 -m benchmarks.velocity_assignment --lmp /path/to/lmp \
  --out benchmarks/results/velocity-assignment
```

The [benchmark](../benchmarks/velocity_assignment.py) and
[archive](../benchmarks/results/velocity-assignment/README.md) retain 392
matched transformed frames and fourteen independent checks. Controls
cover all eight NULL masks, addition, lattice units, simultaneous fields
depending on old velocities, every ramp axis pair, selected/empty groups,
tilted cells, unwrapped coordinates, two dimensions and four particle
shapes. Maximum velocity difference is 1.111e-16. Raw before/after dumps
verify unchanged positions and spin. Independent checks use 100-digit
interpolation and closed constant/NULL/lattice assignments.

A separate audit preserves source ramp overflow with endpoints -1e308 and
1e308: their subtraction overflows before interpolation. Native endpoint
weighting stays finite. Raw source output is unchanged; nonfinite summary
JSON entries are strings.

Together with [creation](velocity-initialization.md),
[thermal scaling](temperature-scaling.md) and
[momentum removal](momentum.md), these provide snapshot equivalents of
the source velocity command's five styles, within their documented limits
for distributed streams, rigid-fix dispatch and script interpretation.
