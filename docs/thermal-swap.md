# Muller-Plathe thermal exchange

`thermal_swap` exchanges kinetic energy between ranked particles in the
low and middle slabs of an orthogonal simulation cell. It provides the
velocity operation used in reverse nonequilibrium thermal-conductivity
calculations.

```python
from matterweave import thermal_swap

result = thermal_swap(state, axis='z', bins=20, swaps=2)
state = result.state
print(result.pairs, result.energy_transfer, result.kinetic_change)
```

The cell is divided into equal half-open slabs. Zero-based slab 0 supplies
the hottest particles and slab bins//2 supplies the coldest. Ranking uses
laboratory translational kinetic energy m*|v|**2/2, including all three
velocity components and excluding spin. At most swaps disjoint pairs are
selected in rank order; fewer are used if either reservoir is exhausted.
Ties use ascending particle ID, independently of State order.

For each selected pair, with current masses and center velocity C,

    C = (m_low*v_low + m_middle*v_middle)/(m_low+m_middle)
    new_v_low = 2*C-v_low
    new_v_middle = 2*C-v_middle

Equal masses exchange velocities exactly up to arithmetic rounding. The
unequal-mass rule preserves total pair momentum and kinetic energy and
generally transfers a different amount than merely swapping the initial
particle energies. Transfer may be negative; no positivity test disables
a selected pair.

## Inputs and results

axis is x, y or z (default z). bins defaults to 20 and must be even,
greater than two and at most 2147483646. swaps defaults to one and must
be a positive integer. ids defaults to all owners; explicit IDs must be
known and unique. max_atoms defaults to 1000000 and bounds the candidate
selection before slab work. Iterators are bounded before group validation.
An orthogonal Cell is required; tilted cells raise ValueError.

wrapped=True maps the selected coordinate into the primary interval on
periodic axes using a full modulo, including multiple winding lengths.
Nonperiodic coordinates and wrapped=False are tested directly against
[0,length). Reservoir upper faces are excluded. Geometry follows the
current cell on every call, including cells restored after NPT. Empty or
unpaired selections return the original State.

ThermalSwap exposes state, pairs of (low_ID,middle_ID), pair_transfers,
energy_transfer, kinetic_change, momentum_change, axis and bins. Transfer
is the measured increase of middle-owner translational kinetic energy.
The event total is the sum of those measured pair transfers. Kinetic and
momentum changes report conservation residuals of the stored velocities.
Exact rational products through subtraction keep these differences
meaningful when individual laboratory terms are much larger. Velocity
reflection uses local offsets and dimensional mass means, allowing finite
results even when a total pair mass or a bare velocity square overflows.
Ranking energies, final velocities and reported diagnostics must fit;
unrepresentable requested results raise ValueError.

Positions, clock, cell, charge, shape, orientation, spin and other State
metadata remain unchanged. This snapshot operation installs no event
schedule, cumulative accumulator or constraint correction. A caller
invokes it after the intended step and maintains its own cumulative
energy tally. The same configuration applied to restored trajectory
snapshots reproduces selected pairs and diagnostics exactly. A cumulative
tally must be retained separately if it is needed across restart.

## Heat flux and use

To derive a flux from a cumulative transfer, divide by elapsed physical
time and cross-sectional area. A periodic reservoir geometry transports
heat in both directions; the one-direction flux uses an additional factor
of two. Conductivity also requires a measured temperature gradient and
consistent units. The API reports transferred energy and does not infer a
converged gradient or conductivity from a short trajectory. Ranking uses
laboratory motion, so a common velocity boost can change selected pairs.

The [example](../examples/thermal_swap.py) accepts an optional run file:

```sh
PYTHONPATH=. python3 examples/thermal_swap.py --axis x --bins 4 --swaps 2
```

## Source references and conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [thermal/conductivity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_thermal_conductivity.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_thermal_conductivity.cpp)

Native follows the code's requirement bins>2; the manual states only that
the count is even. Source reports a cumulative energy tally and makes it
available only on exchange steps. Native returns one measured event.
Source pair selection uses rank/local insertion ordering at exact energy
ties; native uses deterministic ID order. The source advances each slab
list once per selected pair, which native also follows.

Source only corrects a candidate coordinate by one periodic length in
this function. Native full modulo handles arbitrarily wound snapshots.
Source accepts tilted cells but uses Cartesian slab bounds; native
requires orthogonal geometry explicitly. Source finite-body exchanges
also act only on translational velocities. Constraint algorithms can
alter the subsequent transfer; native does not apply them here.

Separate numerical audits retain source skipping a valid cold candidate
whose energy equals its 1e10 missing-owner sentinel, overflowing pair mass
and bare squares, and losing center/transfer information under a large
common boost. Native retains finite reflected velocities and measured
changes. The [archive](../benchmarks/results/thermal-swap/README.md)
contains matched source snapshots and driven trajectories, those audits,
100-digit formulas, closed equal/unequal-mass cases and twelve exact
point/sphere/body ensemble continuation checks.
