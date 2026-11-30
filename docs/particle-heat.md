# Particle heat fields

`particle_heat_exchange` applies the atom-style heat-field rule from the
source heat fix. `particle_heat_rate_exchange` converts explicit
per-particle energy/time rates into one event. This complements
[scalar heat exchange](heat-exchange.md) with independently varying fields.

```python
from matterweave import particle_heat_exchange, particle_heat_rate_exchange

result = particle_heat_exchange(state, energies)
state = result.state
print(result.requested_energy, result.actual_energy, result.mean_factor)
event = particle_heat_rate_exchange(state, rates, dt=.001, every=10)
```

Fields contain one finite signed value per particle in full State order.
Only the selected group/region values act. For selected thermal energy K,
current masses m, laboratory velocities v and per-owner field q,

    factor_i = sqrt((K+q_i)/K)
    increment_i = (factor_i-1)*v_i
    bias = sum(m_i*increment_i)/sum(m_i)
    new_v_i = v_i + increment_i - bias

K is the entire selected group's non-center translational kinetic energy,
not the individual owner's energy. Subtracting the common mass-mean
increment preserves aggregate momentum in exact arithmetic. Different
factors generally change the actual thermal energy by a value different
from sum(q_i), and the update depends on a common laboratory velocity boost.
These are properties of the source atom-style rule.

For two unit masses initially moving at +1/-1, q=(3,0) gives factors
(2,1), velocities +1.5/-1.5 and measured heat 1.25. Boost both original
velocities by +2 and the same fields give 4.5/-.5, with measured heat 5.25.
A uniform q_i=q equals one scalar heat impulse q; it does not equal the
scalar impulse sum(q_i). Requested and actual diagnostics remain separate.

## Selection, state and bounds

Selection options match heat_exchange: ids, region, step, wrapped,
dimension and max_atoms. IDs are known and unique. Region membership
intersects the candidate group using current primary-cell positions by
default, and moving regions use State.step or the explicit selection step.
Default dimension=3 changes all velocity components; dimension=2 changes
x/y and retains z exactly. max_atoms defaults to 1000000 and bounds
candidate IDs. Field iterators are read at most len(State.ids)+1 times.
All field values are validated, including values outside the selection.

Every K+q_i must be nonnegative. A zero individual scale is allowed.
Nonzero selected fields require K>0. An empty selection, all-zero selected
fields or scales all rounded to one return the unchanged State. Invalid
fields, missing/extra values, overdraw, selection errors and unrepresentable
requested results raise ValueError.

ParticleHeatExchange contains state, ids, requested_energies, their
requested_energy sum, factors, unweighted mean_factor, actual_energy,
thermal_before, thermal_after, center_before, center_after, momentum_change
and dimension. Selected IDs, fields and factors follow State order.
Actual energy is measured from non-center kinetic energy of the stored
velocities. Momentum change reports their measured aggregate residual.
Large masses or a common velocity can make intended changes smaller than
stored-velocity precision; diagnostics retain that limitation.

Local group velocities preserve thermal energy about a large boost;
dimensional products, mass means and square-root ratios avoid unnecessary
bare-square, mass-sum and ratio overflow. Nonuniform per-owner velocity
increments and their common bias must be representable, as must final
velocities, scale factors, requested sum and reported energies/momenta.
Uniform fields use the scalar operation directly to retain its stronger
local reconstruction and exact inactive behavior. Extremely small thermal
energy that rounds to zero cannot support nonzero rescaling.

Positions, cell, step, charges, shapes, orientations, spin and other State
metadata remain unchanged. Constraints are not reapplied. No event scheduler
or cumulative energy reservoir is installed. The caller supplies evaluated
fields at each intended event and retains their configuration across restart.

## Rates and examples

particle_heat_rate_exchange(state, rates, dt, every=N, **selection)
forms q_i=rate_i*N*dt using dimensional products. Rates are finite signed
energy/time values, dt is positive and N is a positive integer. State time
is not advanced. Spatial/time-dependent fields can be evaluated explicitly
by the caller before the event.

The [example](../examples/particle_heat.py) accepts an optional run file:

```sh
PYTHONPATH=. python3 examples/particle_heat.py --energies 3 0
PYTHONPATH=. python3 examples/particle_heat.py --rates .1 -.05 --dt .001 --every 10
```

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [heat manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_heat.rst)
- [atom-style implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_heat.cpp)
- [KOKKOS scope](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_heat_kokkos.cpp)

Native follows the implementation's common group-energy denominator and
mass-mean correction. It does not assume the manual's per-owner energy
flux wording implies that sum of those fields is the measured heat. The
reported mean factor matches the source global scalar, which is an
unweighted average over selected owners. The source KOKKOS variant rejects
atom-style fields; the benchmark executes the base implementation.

Source thermal energy subtracts laboratory and center kinetic energies.
Raw squares, total mass, scale ratios and rate products can overflow or
lose fluctuations. Native local/factored arithmetic preserves finite
updates in separate audits. Source zero field at zero motion produces
NaNs; native leaves the State unchanged. Source code allows a zero scale
despite the manual's stated zero-energy rejection. Source cached group
mass, open-region membership and periodic selection differences follow
the [scalar feature's conventions](heat-exchange.md).

The [archive](../benchmarks/results/particle-heat/README.md) retains matched
source per-particle rate fields, scale averages, positions and velocities,
range audits, 100-digit independent formulas, closed requested/measured
energy cases and twelve exact ensemble continuation checks. eHEX coordinate
correction is a separate algorithm outside this API.

[HeatDrive](heat-drive.md) schedules these particle rates inside native
trajectories, with current material fields, active timesteps and exact
absolute-clock protocol continuation.
