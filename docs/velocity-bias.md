# Ramp and deforming-cell velocity fields

`ramp_velocity_bias` and `deformation_velocity_bias` supply prescribed
streaming velocities for [kinetic analysis](kinetic-analysis.md). They
return laboratory velocity vectors in primary particle order, using the
standard library. The fields can be inspected and saved independently of
any force model or thermostat.

```python
from matterweave import ramp_velocity_bias, deformation_velocity_bias, kinetic_analysis

ramp = ramp_velocity_bias(state, 'x', (-.1, .2), 'y', (1., 4.))
thermal = kinetic_analysis(state, bias=ramp)

flow = deformation_velocity_bias(
    state, (.1, -.04, .02, .03, -.01, .02),
    origin_velocity=(-.05, .02, -.01))
partial = kinetic_analysis(state, bias=flow, axes=(1, 0, 1))
drift_free = kinetic_analysis(state, bias=flow, remove_com=True)
```

The [example](../examples/velocity_bias.py) uses an imposed shear field or
reads a native JSON state:

```sh
python3 examples/velocity_bias.py --mode ramp --out flow.json
python3 examples/velocity_bias.py --input fluid.json --mode deform
```

These functions observe a specified field. They do not deform the cell,
modify coordinates or velocities, remap boundary crossings, or install a
thermostat or SLLOD equations of motion. Native integration continues to
follow its configured dynamics. Repeated analysis calls can supply current
cell rates explicitly.

## Clamped ramps

A ramp specifies a velocity axis, two endpoint velocities, a coordinate
axis and two endpoint positions. Axes accept x/y/z or indices 0/1/2. The
position fraction is clamped to [0,1], then interpolates the velocities.
Other velocity components are zero. The profile is constant outside the
specified coordinate interval, rather than extrapolated. Either endpoint
pair may decrease; coordinate endpoints must be distinct.

Optional `lattice=(sx,sy,sz)` supplies positive lattice spacings. It scales
both velocities by the spacing along the velocity axis, and coordinate
bounds by the spacing along the coordinate axis. This follows source
temp/ramp units lattice. Without lattice, inputs use native distance and
time units directly. Spacings are explicit and are not inferred from a
crystal or a force field.

The interpolation uses a convex sum of endpoint velocities, avoiding the
overflow of vhi-vlo for opposite large endpoints. Position fractions also
handle an interval whose unscaled difference overflows. A closed check
uses bounds and velocities from -1e308 through 1e308. Equal coordinate
endpoints raise ValueError instead of defining a zero-width discontinuity.

## Cell deformation fields

For the current restricted triclinic cell matrix H and fractional
coordinate lambda, the streaming velocity is

    v_stream = Hdot * lambda + origin_velocity

`cell_rates` is the six-tuple (lx_dot,ly_dot,lz_dot,xy_dot,xz_dot,yz_dot).
It contains actual length and tilt derivatives in distance/time units,
not strain rates. The corresponding Cartesian components are

    vx = lx_dot*lambda_x + xy_dot*lambda_y + xz_dot*lambda_z + origin_vx
    vy = ly_dot*lambda_y + yz_dot*lambda_z + origin_vy
    vz = lz_dot*lambda_z + origin_vz

`origin_velocity` is the velocity of the cell's lower origin; it defaults
to zero. For length changes about the box center it is minus one-half of
the three length derivatives. State's current cell origin is zero, so
fractional coordinates refer to that origin. A cell is required even for
an empty selection. Source h_rate uses a different internal order for its
three tilt entries; the public tuple above follows Cell.tilts=(xy,xz,yz).

## Coordinate and group conventions

Default wrapped=True folds periodic fractional coordinates into [0,1),
matching the primary-box coordinates read by source temp/ramp and
temp/deform. Nonperiodic directions retain their fractions. For tilted
cells, a ramp then uses the Cartesian coordinate reconstructed from these
wrapped fractions. Open states use their positions directly for ramps.
The wrapped field assigns each primary owner a velocity; translating an
owner by complete periodic lattice vectors preserves that field.

Set wrapped=False to evaluate a laboratory field at the stored unwrapped
position instead. That option changes the field's image convention, rather
than reconstructing a different trajectory. At a periodic boundary the
wrapped field generally jumps; integration would need its own appropriate
velocity-remapping policy, which these observation functions do not apply.

`ids` restricts the field, returning zero rows outside that group. When
measuring only that group, pass the same ids to kinetic_analysis. Default
max_atoms=1000000 bounds selected particles. Invalid IDs, flags, axes,
rates, lattice spacings and nonrepresentable field values raise ValueError.

## Source and analytic validation

Definitions follow the pinned
[ramp manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_ramp.rst),
[deformation manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_deform.rst),
[ramp source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_ramp.cpp),
[deformation source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_deform.cpp)
and [deformation rate setup](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp).
KOKKOS variants implement the same clamping and fractional velocity map.
Native kinetic composition also supports deformation followed by component
selection or COM removal, as the source's internal temperature option does.

The [benchmark](../benchmarks/velocity_bias.py) archives decks, raw output,
fields, kinetic moments and [results](../benchmarks/results/velocity-bias/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.velocity_bias --lmp /path/to/lmp \
  --out benchmarks/results/velocity-bias
```

All controls run zero steps and retain the initial static source frame.
Source deformation uses true normal strain rates and engineering tilt
rates, which are defined at initialization even for run zero. Matched
controls cover all nine ramp axis pairs, box/lattice units, groups,
orthogonal/skew/unwrapped states, full/shear-only cell rates, internal
partial/COM temperatures and point/sphere/body/mixed particles. Independent
checks use 100-digit tilted-coordinate equations, length/time unit changes
from 1e-200 through 1e200, and a closed clamped ramp. Twelve native ensemble
continuations preserve both prescribed fields and every composed kinetic
measurement exactly.
