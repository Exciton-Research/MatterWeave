# Bias-preserving temperature rescaling

`temperature_rescaling` sets a selected snapshot's translational thermal
temperature while preserving its specified velocity bias. The result
includes the corrected State and complete before/after kinetic data.
`rescale_temperature` returns just the State. Both use the standard library.

```python
from matterweave import temperature_rescaling, rescale_temperature, ramp_velocity_bias

state = rescale_temperature(state, .2)
result = temperature_rescaling(state, .1, ids=(0, 2), remove_com=True)
print(result.factor, result.before.temperature, result.after.temperature)

flow = ramp_velocity_bias(state, 'x', (-.1, .2), 'y', (1., 4.))
result = temperature_rescaling(state, .1, bias=flow, axes=(1, 0, 1))
state = result.state
```

The [example](../examples/temperature_scaling.py) rescales a closed
two-particle fixture or reads a native JSON state:

```sh
python3 examples/temperature_scaling.py --target .2 --out scaled.json
python3 examples/temperature_scaling.py --input flow.json --target .1 --remove-com
```

This is one explicit velocity operation. Use
[TemperatureRescale](temperature-rescale.md) for scheduled integration control. It does not create random velocities or alter a saved
trajectory in place.

## Thermal field and preserved motion

Options follow [kinetic analysis](kinetic-analysis.md): ids, axes,
remove_com, bias, dimension, extra_dof, constraint_dof, boltzmann and
max_atoms. First an optional prescribed bias is subtracted. With
remove_com=True the selected mass-weighted residual center velocity is
also removed for the temperature measurement. Enabled thermal components
are then multiplied by

    factor = sqrt(target / current_temperature)

The prescribed field and residual center velocity are restored afterward.
Components excluded by axes retain their original velocity exactly.
Unselected particles and every other State field, including finite-body
spin, remain unchanged. Thus remove_com=True preserves the group's drift
while setting its thermal temperature; it does not zero that drift.
Use [momentum correction](momentum.md) when the drift itself should be
removed.

The default measurement includes all three translational components,
without subtracting drift. Default extra_dof=dimension follows source
velocity scale with compute temp; use extra_dof=0 for an unadjusted
component population. Temperature is in energy units when boltzmann=1.
Other positive Boltzmann constants change the scalar conversion while
the kinetic tensor stays in native energy units. This operation does not
rescale sphere/body rotational temperature.

## Zero fields, groups and numerical range

Target must be finite and nonnegative. A positive target requires a
nonzero current temperature; a stationary field cannot supply a direction
for rescaling. Zero degrees of freedom likewise cannot normalize a positive
target. Target zero removes enabled thermal motion while retaining its
bias, including when current temperature or degrees of freedom is zero.
An empty selected group is a no-op. Invalid groups, arrays, flags and
kinetic settings fail through the same validation as kinetic_analysis.

Supplied bias arrays and ID/component generators are captured once so
before and after measurements use the same settings. Explicit constraint
counts follow kinetic_analysis; an empty group contributes zero constraints
even if State has global constraint metadata. A partial constrained group
needs its own explicit count. The operation does not reapply molecular
velocity constraints after scaling; the caller controls that projection.

The ratio's square root uses binary exponents rather than constructing a
possibly overflowing or underflowing ratio. Native tests preserve target
temperatures 2e200 and 2e-200 from reciprocal initial scales. Restored
velocities sum the prescribed bias, retained center and scaled thermal
component accurately, so scaling downward does not lose the small output
through subtracting nearly equal large velocities.

The result records the actual achieved temperature. If a positive target's
thermal field disappears entirely on restoring a large streaming velocity,
ValueError reports that the target cannot be resolved at that velocity.
Finite factors and representable velocity/moment outputs are required.
Temperature and retained drift agree up to floating-point precision.

`TemperatureRescaling` contains state, target, factor, before and after.
The latter two are full KineticAnalysis records, including selected IDs,
thermal rows, tensor, energy and degrees of freedom. A positive target
already equal to the current temperature returns the original State.

## Source and independent validation

Conventions follow the pinned
[velocity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst)
and [Velocity::scale/rescale implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp).
Source temp/com, temp/partial and temp/ramp controls explicitly use bias yes
to preserve the corresponding streaming field or excluded components.
The base velocity command has no separate accelerator suffix; its
temperature compute can have an accelerated variant.

Two separate source audits retain ratio overflow and underflow before its
square root. Source yields infinity or zero temperature from target/current
ratios 1e400 and 1e-400, while native achieves both finite requested
temperatures. These cases are excluded from matched finite-control errors.
Native target-zero and empty-group handling are explicit extensions:
source rejects a zero current temperature or a static empty velocity group.

The [benchmark](../benchmarks/temperature_scaling.py) retains source decks,
raw before/after velocity and spin dumps, kinetic measurements and
[results](../benchmarks/results/temperature-scaling/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.temperature_scaling --lmp /path/to/lmp \
  --out benchmarks/results/temperature-scaling
```

Each control performs a run-zero measurement before and after a single
velocity scale command. Matched controls cover laboratory, COM, partial
and ramp temperatures, default/zero extra degrees, zero and positive
targets, unequal masses, selected groups, skew/unwrapped coordinates,
finite particles and actual source SHAKE constraints. Independent
100-digit equations combine prescribed biases, COM removal and component
selection, and separately verify extreme ratios. Twelve point/sphere/body
ensemble continuations produce identical corrected snapshots and kinetic
diagnostics after restart.

[Flow temperature helpers](flow-thermal.md) use a prepared State and CellFlow
model to sample streaming, observe thermal motion and rescale selected thermal
velocities. They do not add a potential style or install a thermostat.
