# Scheduled temperature control relative to flow

FlowTemperatureControl applies an existing TemperatureRescale or
BerendsenTemperature model to translational motion relative to an embedded
CellFlow streaming field. It restores the flow after changing thermal
velocities, following source fix_modify temp with compute temp/deform.

```python
from matterweave import CellFlow, TemperatureRescale, FlowTemperatureControl

flow = CellFlow(shear_rates=(.015,-.007,.011), remap='none')
bath = FlowTemperatureControl(
    TemperatureRescale(.03, every=2, fraction=.7, window=.0001), flow)
# Supply both flow and bath as potentials to actuate the cell and thermostat.
```

The flow object supplies the current-cell velocity field. Embedding it in
this wrapper does not itself change the cell. Include it separately among
the run's potentials when cell actuation is desired. Thermostat selection is
supplied by the embedded control and is independent of the flow's particle
remapping group.

For scheduled rescaling, T_effective=(1-fraction)*T_current+fraction*T_target
outside the control's window. For Berendsen relaxation,
T_effective=T_current+(dt/damping_time)*(T_target-T_current). The current
thermal temperature excludes flow and optional COM motion. Source/default
extra DOF, partial axes, explicit groups, dynamic regions, target expressions
and ramps retain the underlying
[rescaling](temperature-rescale.md) or [Berendsen](berendsen.md) conventions.
In particular, rescaling fractions lie in (0,1]; source also rejects zero.
A scheduled action with fewer than one DOF is skipped, while zero measured
temperature is rejected. Negative effective temperature fails before returning
a changed State.

## Selection, timing and geometry

The streaming field follows [flow thermal helpers](flow-thermal.md): wrapped
primary representatives by default, continuous unwrapped coordinates when
wrapped=False, centered axial origin velocity by default, or an explicit
origin_velocity override. Cadence and region membership are resolved before
sampling the selected streaming field. Unselected owners and inactive axes
retain their velocities; finite-particle rotation and all other physical
metadata remain unchanged.

The wrapper uses a nonnegative step_offset in addition to its control's own
offset. Protocols rebase this wrapper offset to preserve the absolute cadence,
region time and ramp/expression clock. Checkpoints embed both models, offsets
and current physical force phase, without relying on original input files.
Berendsen relaxation uses each executed step's actual dt. response(state,dt)
returns TemperatureRescaleResponse for these deterministic controls, with scheduled/applied flags, target,
effective temperature, before/after observations and per-action removed
thermal energy. It does not maintain a cumulative heat ledger. apply returns
only the corrected State; standalone scheduled-rescaling responses can omit
dt, while Berendsen responses require it.

Cell and temperature operations execute in the listed potential order. Thus
[flow,bath] measures after the cell operation and [bath,flow] measures before
it. Both orders are reproduced against source. Position remap x changes
coordinates without updating velocities; subtracting a prescribed flow field
does not install SLLOD dynamics or velocity-boundary remapping. The default
example uses remap none. Coordinate remapping modes and wrapped/unwrapped
sampling remain explicit choices.

Point/sphere/body NVE, NVT and Langevin paths retain the existing end-control
behavior and complete checkpoints, including pressure output disabled.
Rotational temperatures are not controlled. Existing restrictions for cell
operators and end-of-step velocity operations remain active, including RATTLE
incompatibility. Each required sampled velocity and resulting state must stay
finite and representable. The wrapper does not add forces or potential energy
and does not define a conserved extended energy.

```json
{"style":"flow_temperature_control",
 "control":{"style":"berendsen_temperature","temperature":0.03,
            "damping_time":0.1,"particles":[0,1]},
 "flow":{"style":"cell_flow","axial_rates":[0,0,0],
         "shear_rates":[0.015,-0.007,0.011],"remap":"none"}}
```

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[temp/rescale manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_rescale.rst),
[fix_temp_rescale.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_temp_rescale.cpp),
[temp/berendsen manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_berendsen.rst),
[fix_temp_berendsen.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_temp_berendsen.cpp),
[temp/deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_deform.rst) and
[compute_temp_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_deform.cpp).

The [benchmark](../benchmarks/flow_temperature_control.py) and
[raw controls](../benchmarks/results/flow-temperature-control/README.md) contain
768 matched source configurations and 9,984 actual trajectory frames. They
span both control modes and operation orders, both cell geometries, all/
selected owners, plain/partial/COM temperature, free/Morse forces, two timesteps,
constant/ramped targets and x/none coordinate remapping. Independent completed
source temperature computes avoid reporting the integration compute's cached
pre-rescale temperature. Source general mixed axial/shear integration is not
used as a finite-step reference; these controls use the compatible pure-shear
family described in [constant flow](cell-flow.md).

Forty-eight independent 100-digit action-law checks verify effective
thermostat temperature, factor and restored velocities. Eighty-four native
geometry/bath/protocol controls include deleted-input variable-dt protocols.
All 888 complete physical checkpoint continuations are exact, including all
kinetic/rotational energies, cell and pressure state. Five legacy plain
rescaling/Berendsen checkpoints continue byte-for-byte with the optional bias
path disabled. Maximum source position error is 6.22e-15, velocity error
2.50e-16, force error 5.76e-16, cell error 8.05e-15 and thermal tensor/error
1.95e-16. Independent action-law error is below 4.45e-16.

[Flow-aware stochastic control](flow-stochastic-temperature.md) extends
flow_temperature_control to embedded CanonicalVelocityRescale and
CSLDTemperature models, including projected thermal noise and random restart.
