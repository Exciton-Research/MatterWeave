# Berendsen temperature coupling

BerendsenTemperature relaxes selected translational temperature after each
completed integration step, following source fix temp/berendsen:

```python
from matterweave import BerendsenTemperature

bath = BerendsenTemperature(.2, damping_time=.1, remove_com=True)
```

For the current measured temperature T, target Tstar and active timestep dt,

    T_effective = T + (dt/damping_time)*(Tstar-T)
    factor = sqrt(T_effective/T)

The operation scales the measured thermal field by factor. damping_time
is a positive time, rather than a fixed per-step fraction. Changing dt
changes the coupling at the next completed step. In an unforced fixed
group with a constant target, the discrete recurrence is
T_n=Tstar+(T_0-Tstar)*(1-dt/damping_time)^n.

## Fields, targets and phase

Selection, bias and target conventions follow
[TemperatureRescale](temperature-rescale.md): particles, optional current
region, axes, remove_com, extra_dof, boltzmann, parameters and max_atoms.
Default extra_dof=3 follows source temperature measurement; only selected
translational components are controlled. A retained mass-center bias and
components excluded by axes remain unchanged. Intrinsic sphere/body spin,
positions, charges, charge velocities and contact memory are preserved.

A target is a nonnegative number or a step expression. Pair
final_temperature with ramp_steps for an embedded linear ramp;
start_step defaults to zero. Expressions use the absolute step relative
to start_step. Ramps clamp beyond their duration. Current regions and
target clocks retain absolute steps across protocols through the embedded
step_offset supplied by the protocol engine. Bath-chain ramps retain their
existing stage-local convention. Direct runs use zero offset by default.

The initial frame remains unchanged. Every advanced step applies the
coupling after the complete kick and other bath operations, before
reporting kinetic energy and pressure. Written order applies when combined
with other scheduled velocity operations. Applying another thermostat
alongside this control applies both operations. Native rejects RATTLE and
minimization combinations. Point, sphere and body paths support the existing
NVE, Langevin, temperature-chain and pressure integrations.

Fewer than one selected degree of freedom produces a no-op without target
evaluation. Otherwise zero current temperature raises ValueError, including
a zero target. A timestep greater than damping_time is accepted when its
effective temperature remains finite and nonnegative; a negative effective
temperature is rejected before velocities change. Complete cooling can
produce zero thermal motion, which cannot be rescaled on the next action.

## Arithmetic, diagnostics and continuation

The temperature increment is formed from the complete dimensional
expression before rounding, without separately overflowing target/T or
underflowing dt/damping_time. The square-root factor uses the existing
finite-range rescaling kernel. Target equality remains inactive even when
a separately evaluated dt/damping_time would exceed the floating range.
Finite targets, achieved thermal fields and velocities remain required.

response(state,dt) returns TemperatureRescaleResponse with the requested
and effective targets, factor, before/after kinetic records and
energy_removed. Positive energy_removed denotes thermal energy removed
at this action. apply(state,dt=...) returns only State. No cumulative heat
ledger is stored, and extended energy is unavailable. The benchmark sums
these records independently and compares them with the source fix's
cumulative energy output. Native checkpoints retain the complete coupling,
selection, target/region clock and cached pre-impulse force phase, along
with body, charge, contact and ensemble state.

## Inputs and validation

Style berendsen_temperature accepts temperature, positive damping_time,
optional final_temperature/ramp_steps/start_step, particles, region, axes,
remove_com, extra_dof, boltzmann, parameters and max_atoms. See the
[input](../examples/berendsen.json) and [runner](../examples/berendsen.py):

```sh
PYTHONPATH=. python3 examples/berendsen.py
PYTHONPATH=. python3 -m matterweave --input examples/berendsen.json \
  --backend numpy --pressure --checkpoint bath.npz
```

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_berendsen.rst),
[coupling implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_temp_berendsen.cpp),
[temperature](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp.cpp),
[COM bias](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_com.cpp) and
[partial temperature](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_partial.cpp).
Source numeric ramps use run start/stop duration. Native embeds and clamps
its explicit duration; matched controls use equal durations. The source
also retains its own cumulative heat counter; native provides per-action
records. Source nonfinite square-root/ratio behavior is guarded explicitly.

The [archive](../benchmarks/results/berendsen/README.md) contains 585 matched
source controls and 25126 frames, 32 independent 100-digit recurrence/path
checks, two separate range audits and 617 exact continuations. A source
protocol changes timestep across a nonaligned boundary while retaining
moving-region membership and an absolute target expression. Further native
continuations cover all shapes/ensembles, active MDR memory, dynamic charge
phase and deleted-input protocols.

[Berendsen pressure coupling](berendsen-pressure.md) uses potential style
berendsen_pressure for selected/coupled cell relaxation, partial dilation
and exact cached-force continuation with supported NVE/NVT/Langevin dynamics.

[Flow-aware temperature control](flow-temperature-control.md) adds the
flow_temperature_control style with embedded control and flow specifications,
optional wrapped/origin choices, and a saved absolute-step offset.
