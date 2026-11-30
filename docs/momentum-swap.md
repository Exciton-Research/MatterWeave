# Muller-Plathe momentum exchange

`momentum_swap` reflects one velocity component between ranked particles
in the low and middle slabs of an orthogonal cell. It provides the
momentum-transfer operation used in reverse nonequilibrium viscosity
calculations.

```python
from matterweave import momentum_swap

result = momentum_swap(state, velocity_axis='x', axis='z', bins=20,
                       swaps=2, target=.5)
state = result.state
print(result.pairs, result.momentum_transfer, result.kinetic_change)
```

The spatial axis selects equal half-open slabs. Zero-based slab 0 supplies
nonnegative velocity components; slab bins//2 supplies nonpositive ones.
Default target=None selects the most positive and most negative values.
A positive finite target selects values closest to +target/-target,
respectively. Zero components are eligible, following the source code.
Equal rank uses ascending particle ID, independently of State order.

Each ranked pair is used once, up to swaps pairs or reservoir exhaustion.
Only velocity_axis is reflected about that pair's mass-weighted center:

    C = (m_low*v_low + m_middle*v_middle)/(m_low+m_middle)
    new_v_low = 2*C-v_low
    new_v_middle = 2*C-v_middle

Other velocity components and spin remain unchanged. Equal masses exchange
the component directly. Unequal masses preserve the pair momentum and
kinetic energy in exact arithmetic. Stored-velocity rounding produces
measurable conservation residuals, especially when a correction is below
the precision of a much larger velocity or mass-weighted reservoir.

## Inputs, geometry and diagnostics

velocity_axis defaults to x and axis to z; each is x, y or z. Equal axes
are allowed. bins defaults to 20 and must be even, greater than two and
at most 2147483646. swaps is a positive integer, default one. target=None
means an actual unbounded magnitude ranking; finite targets must be
positive. IDs default to all owners and explicit selections must be known
and unique. max_atoms defaults to 1000000 and bounds candidate IDs before
slab work, including iterators.

An orthogonal Cell is required. wrapped=True fully reduces periodic
coordinates modulo the current cell length. Nonperiodic coordinates or
wrapped=False use the supplied coordinates directly; values outside the
primary interval [0,length) do not enter either reservoir. Upper slab
faces are excluded. Each call uses the current cell, including a restored
NPT cell. Empty or unpaired selections return the original State.

MomentumSwap contains state, pairs of (low_ID,middle_ID), pair_transfers,
momentum_transfer, kinetic_change, momentum_change, velocity_axis, axis,
bins and target. Transfer is the measured velocity_axis momentum change
of the low owner, following the source tally's sign; it is normally
negative. It is the opposite of momentum received by the middle owner
when conservation is exact. The event total sums measured pair transfers.
Kinetic and momentum changes are measured residuals of all exchanged
owners. Source cumulative tallies use the ideal pair formula and may
differ from measured stored-velocity changes under extreme rounding.

Local offsets and dimensional mass means avoid unnecessary mass-sum and
weighted-momentum overflow. Finite-target ranking subtracts exact input
values before ordering, retaining distinctions below the target's floating
point spacing. Diagnostics keep exact products through subtraction,
allowing finite measured changes even when separate laboratory kinetic
energies cannot be represented. Final velocities and requested diagnostics
must fit; otherwise ValueError is raised.

Positions, cell, step, shapes, orientations, charges, spin and other State
metadata remain unchanged. Constraints are not reapplied. No event
schedule or cumulative accumulator is installed. Callers invoke events
at their intended times and retain any cumulative tally separately.
Applying the same configuration to restored trajectory snapshots gives
exactly the same pairs, velocities and diagnostics.

## Momentum flux and use

An imposed flux requires cumulative transferred momentum divided by
elapsed physical time and cross-sectional area. Periodic transport splits
between two directions, so a one-direction flux uses an additional factor
of two. Viscosity also requires a measured shear-velocity gradient and
consistent units. This function reports an exchange event and does not
infer a converged viscosity from a short run.

The [example](../examples/momentum_swap.py) reads an optional run file:

```sh
PYTHONPATH=. python3 examples/momentum_swap.py --axis z --velocity-axis x \
  --bins 4 --swaps 2 --target .3
```

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [viscosity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_viscosity.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_viscosity.cpp)

Native follows the code's bins>2 requirement and includes zero velocity
components despite the manual's strictly positive/negative wording.
Source reports a cumulative momentum tally only on exchange steps;
native returns one measured event. Source local/rank insertion order can
differ from native deterministic ID ties. Native requires an orthogonal
cell; source accepts tilted geometry but tests Cartesian slabs.

Source INF is the finite constant 1e10. It also uses that value as a
missing-owner distance sentinel. Consequently large speeds can be ranked
differently, a zero component can make the source skip an otherwise valid
pair, and finite targets whose candidate distance is exactly 1e10 can
also be skipped. Native unbounded ranking and explicit candidate lists
avoid those cases. Source target subtraction can lose all ordering at a
large finite target; native retains exact distances. Source reflection
forms raw weighted momenta and mass sums; separate audits retain overflow
there. Source periodic correction in this operation handles only one
winding length, while native uses full modulo.

The [archive](../benchmarks/results/momentum-swap/README.md) retains matched
source snapshots/trajectories and full-precision cumulative tallies,
separate selection/range audits, 100-digit component formulas, closed
equal/unequal-mass cases and twelve exact ensemble continuation checks.
