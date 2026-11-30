# Scheduled translational temperature rescaling

TemperatureRescale adjusts selected thermal velocities after completed
steps, following source fix temp/rescale:

```python
from matterweave import TemperatureRescale

heat = TemperatureRescale(.2, every=3, window=.01, fraction=.5,
                          remove_com=True)
```

At a scheduled action it measures the selected temperature T. If
abs(T-target)>window, it sets T_effective=(1-fraction)*T+fraction*target
and multiplies thermal velocities by sqrt(T_effective/T). window is
nonnegative and fraction lies in (0,1]. A difference exactly equal to the
window is left unchanged. Convex interpolation and window comparisons use
exact arithmetic on the finite input temperatures, followed by rounding
of the effective target. The factor uses binary exponents, so a finite
factor can survive overflow or underflow of target/T.

## Selection, thermal bias and degrees of freedom

particles selects persistent IDs; optional region intersects those IDs
with a current native volume. Moving, breathing and nested Boolean
regions are embedded and queried only on scheduled actions. An empty
selection is a no-op. max_atoms defaults to one million and bounds the
owner count examined. Region membership follows [native volume rules](one-way.md),
including the documented open-region difference from source.

axes defaults to (1,1,1). Excluded components stay unchanged. remove_com=True
subtracts the selected mass-center velocity for the temperature measurement
and restores it after scaling. This preserves drift; use
[MomentumControl](momentum-control.md) to remove it. Intrinsic sphere/body
spin, positions, forces, charge velocities, contact history and other
snapshot metadata remain unchanged.

The measurement follows [kinetic analysis](kinetic-analysis.md), with
extra_dof=3 and boltzmann=1 by default. Degrees of freedom are
active_axes*N-(active_axes/3)*extra_dof for unconstrained trajectories.
The selected group is recounted on each action. With fewer than one degree
of freedom, no action or target evaluation occurs. Otherwise zero current
temperature raises ValueError, including a zero target or a wide window,
as in the source scheduled thermostat. A positive field can be cooled to
target zero. Rescaling a zero field cannot generate motion.

## Targets, timing and energy

A numeric temperature defines a constant target. Pair final_temperature
with positive ramp_steps for a linear ramp; start_step defaults to zero.
The ramp is clamped before its beginning and after its end. A temperature
expression instead uses s=absolute_step-start_step and optional named
parameters; it cannot also define a linear ramp. Targets must be finite
and nonnegative whenever evaluated. Expressions and region poses remain
unevaluated during unused initial or intermediate force evaluations.

The initial integration frame is retained. Each advanced step acts when
absolute_step%every==0, after the completed kick and bath operations,
before kinetic energy and pressure are reported. Written order determines
interaction with other scheduled velocity operations. Minimization and
RATTLE combinations are rejected. Point, sphere and body integration
supports NVE, Langevin and the existing thermostat/pressure paths.

This operation itself provides temperature control. Combining it with
another temperature bath applies both operations; native continuation
checks verify the resulting phase, without interpreting that combination
as a single equilibrium thermostat. Source thermostat cache and native
current-temperature conventions are described under
[momentum control](momentum-control.md); general triclinic splitting
retains the [existing native convention](triclinic-pressure.md).

response(state) returns TemperatureRescaleResponse with the corrected
state, scheduled/applied flags, requested/effective targets, factor, full
before/after kinetic records and energy_removed. Positive energy_removed
means removal from the selected thermal field. Inactive schedules have
None targets/measurements; empty or zero-degree groups have no target.
This is a per-action diagnostic. No cumulative heat counter or source
ecouple/econserve observable is stored. Extended energy is unavailable.
The benchmark independently sums action records and compares that sum
with the source fix's cumulative energy output.

Checkpoints embed the model, target clock, selection and region. They retain
pre-impulse velocity-dependent force caches, body and charge phases,
contact history and bath/piston state. The first resumed frame does not
repeat a saved action. Target ramps use the absolute clock through staged
protocols and restarts, rather than restarting at a stage boundary.

## Inputs and source references

Style temperature_rescale accepts the constructor options shown above.
See the [input](../examples/temperature_rescale.json) and
[runner](../examples/temperature_rescale.py):

```sh
PYTHONPATH=. python3 examples/temperature_rescale.py
PYTHONPATH=. python3 -m matterweave --input examples/temperature_rescale.json \
  --backend numpy --pressure --checkpoint heat.npz
```

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_rescale.rst),
[rescaling implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_temp_rescale.cpp),
[temperature](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp.cpp),
[COM bias](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_com.cpp) and
[partial temperature](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_partial.cpp).
Source accepts fractions above one despite its manual's stated (0,1]
range; native enforces the documented fractional interpolation range.
Native numeric ramps have an explicit embedded duration and clamp beyond
it. Source numeric ramps use run start/stop settings. Matched controls
use the same duration; expression targets use matching absolute steps.
Source dynamic-group controls explicitly recount temperature degrees of
freedom. See [validation results](../benchmarks/results/temperature-rescale/README.md)
for trajectories, energy sums, analytic pulse paths and continuation.

The archive records 588 matched source controls and 25284 frames,
26 independent checks, two separate source range audits and 620 exact
continuations. Maximum matched velocity error is 1.444e-15; summed action
energy differs from source cumulative heat by at most 1.843e-14.

At protocol boundaries, an embedded step_offset translates the engine
stage clock to the absolute schedule and region/target clock. Direct runs
use zero by default. Regression controls cross a stage boundary that is
not divisible by the event interval, and resume on both sides.

[BerendsenTemperature](berendsen.md) supplies the related every-step weak
coupling with an explicit damping time and the current integration timestep.

[Flow-aware temperature control](flow-temperature-control.md) adds the
flow_temperature_control style with embedded control and flow specifications,
optional wrapped/origin choices, and a saved absolute-step offset.
