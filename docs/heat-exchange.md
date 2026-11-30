# Scalar heat exchange

`heat_exchange` adds or removes an explicit amount of translational thermal
kinetic energy while retaining the selected particles' center velocity.
`heat_rate_exchange` converts a scalar energy/time rate into one event's
heat. `apply_heat` returns only the corrected State.

```python
from matterweave import heat_exchange, heat_rate_exchange

impulse = heat_exchange(state, .01, ids=(0, 2))
state = impulse.state
print(impulse.factor, impulse.actual_energy, impulse.momentum_change)
event = heat_rate_exchange(state, rate=.1, dt=.001, every=10)
```

For current selected masses m, center velocity V and thermal energy K,

    K = sum(m*|v-V|**2)/2
    factor = sqrt((K+energy)/K)
    new_v = V + factor*(v-V)

Energy is signed: positive values heat and negative values cool. Removing
exactly K is allowed and leaves the center velocity. Removing more raises
ValueError. Nonzero heat requires a nonempty selection with nonzero K.
Zero heat leaves the original State unchanged, including an empty or
zero-temperature selection. A scale that rounds to one also returns the
original State without reconstructing its velocities.

## Selection, state and diagnostics

ids defaults to all particle IDs. An optional Region intersects that group,
using the existing [region membership convention](region-kinetics.md).
wrapped=True tests primary-cell coordinates; wrapped=False tests unwrapped
positions. Moving regions use State.step, or explicit nonnegative step.
The optional step affects selection only. max_atoms defaults to 1000000
and bounds candidate IDs before region selection. Invalid/duplicate IDs,
nonfinite energy, invalid dimension or exceeded limits raise ValueError.

Default dimension=3 includes all Cartesian velocity components.
dimension=2 changes x/y and retains z exactly. Positions, cell, clock,
charges, particle shapes, orientations, spin and topology metadata remain
unchanged. Thermal energy excludes center translation and rotational
energy. Constraints are not reapplied by this snapshot operation.

HeatExchange contains state, ids in State order, requested_energy,
actual_energy, factor, thermal_before, thermal_after, center_before,
center_after, momentum_change and dimension. Actual energy is the change
in measured non-center translational energy of the stored velocities.
Rounding can make it differ from requested energy, especially for small
impulses about a large common velocity. Momentum change reports the
measured difference without requiring either total momentum to fit first.

Local velocity offsets retain small fluctuations about a large common
velocity. Dimensional weighted products and factored square-root ratios
avoid unnecessary overflow in mass sums, bare velocity squares and energy
ratios. The requested final energies, velocities, scale and diagnostics
must be representable; otherwise ValueError is raised. Thermal energy
that underflows to zero cannot be heated through this rescaling rule.

## Rates and continuation

heat_rate_exchange(state, rate, dt, every=N, **options) applies
energy=rate*N*dt. rate is a finite signed scalar, dt is positive and N is
a positive integer. Products are combined dimensionally before rounding.
Neither function advances time or installs an integration schedule.
A caller applies an event after the intended integration step and retains
its own rate/interval/region configuration. Evaluated scalar time-dependent
rates can be supplied on each call.

This API covers scalar HEX impulses. [Particle heat fields](particle-heat.md)
provide the separate atom-style rule. [HeatDrive](heat-drive.md) adds scheduled scalar and particle rate actions
to trajectories. eHEX coordinate corrections are outside this scalar operation. Existing trajectory checkpoints reproduce snapshot impulses
when the caller supplies the same event configuration after restart.

The [example](../examples/heat_exchange.py) accepts an optional run file:

```sh
PYTHONPATH=. python3 examples/heat_exchange.py --energy .001
PYTHONPATH=. python3 examples/heat_exchange.py --rate .1 --dt .001 --every 10
```

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [heat manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_heat.rst)
- [scalar and atom-style implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_heat.cpp)
- [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_heat_kokkos.cpp)
- [eHEX scope](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_ehex.rst)

Source scalar heat is rate*Nevery*dt; its reported global scalar is the
most recent velocity scale, rather than energy. Constant and evaluated
equal-style rates are compared directly. Native uses current selected
masses; source caches the whole-group mass at initialization and recomputes
it for region selections. KOKKOS was inspected but not executed.

Source obtains thermal energy by subtracting center kinetic energy from
laboratory kinetic energy. This loses small fluctuations about a large
boost and can overflow raw squares, mass sums, scale ratios or rate
products. Native local/factored calculations preserve finite results in
those audited cases. Source zero heat with zero motion produces NaN
velocities; native returns the unchanged State. Source rejects an empty
group or region even for zero heat. Source permits scale zero in its code,
despite the manual describing a zero-energy rejection.

OpenRegion follows physical volume membership in native selection. The
source open block audited here matches all particles through its open
surface membership path; the separate audit retains this difference.
The source atom-style branch uses different per-owner scales and a
velocity correction; it has a separate [particle-field API](particle-heat.md).

The [archive](../benchmarks/results/heat-exchange/README.md) retains matched
source inputs, dumps, scales and native events, separate range/selection
audits, 100-digit independent formulas, closed heating/cooling/rate cases
and exact point/sphere/body ensemble continuation checks.
