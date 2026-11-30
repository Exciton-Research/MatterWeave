# Particle, region and local value reductions

`particle_reduce` reduces a finite scalar or vector field over selected
owners, optionally intersecting a geometric region. `reduce_values` applies
the same operations to explicit local rows, such as bond measurements.
Both use the standard library and leave State unchanged.

```python
from matterweave import particle_reduce, reduce_values

mean_velocity = particle_reduce(state, state.velocities, mode='ave')
inside = particle_reduce(state, state.velocities, mode='avesq', region=region)
maximum = particle_reduce(state, values, mode='max', replace=((1, 3), (2, 3)))
bond_statistics = reduce_values(bond_rows, mode='max', replace=((1, 3), (2, 3)))
print(mean_velocity.values, maximum.owners)
```

The ten modes are sum, min, minabs, max, maxabs, ave, sumsq, avesq,
sumabs and aveabs. `mean` is an alias of ave. Squared modes square each
value before reducing; absolute modes reduce absolute values. Means divide
by the number of selected rows, without mass weighting. Different columns
are independent. Units follow the supplied quantity, squared for squared
modes. No thermodynamic normalization applies.

Inputs contain one finite real scalar or equal-width numeric row per
primary owner. All rows are checked, including unselected owners. Boolean
values contribute zero/one. Complex values, strings, nonfinite inputs and
inconsistent widths raise ValueError. `ids` selects contributing particles.
Region membership follows [region kinetic analysis](region-kinetics.md),
including moving/Boolean regions, State.step, optional step overrides,
primary wrapping by default, and wrapped=False for unwrapped coordinates.
Open region faces retain the native enclosed-volume membership convention.

`ValueReduction` records count, row, columns, scalar, canonical mode and
the winning original row indices for extrema (None for additive modes).
Its values property returns a float/None for scalar input or a tuple for
vector input. `ParticleReduction` adds selected ids and the winning owner
IDs in owners. Extrema ties select the smallest persistent particle ID,
independently of storage order; explicit local rows select the first row.
The serial source instead keeps the first encountered local owner;
distributed source selection also depends on rank. Tied replacement values
can therefore differ even when the extremum agrees.

Empty sum, sumabs and sumsq results are zero. Empty averages and extrema
are None, with no winning owner. `reduce_values((), columns=3)` preserves
three output components when no rows are available; default empty input
is scalar. This differs from source's numeric empty sentinels and zero
averages. Source controls verify those conventions separately.

## Values at an extremum

`replace` contains one-based (target,criterion) column pairs for min/max.
The criterion column chooses an owner by its extremum; the target takes
that owner's original value. Multiple targets can share a criterion.
In the example, columns one and two can contain bond endpoint IDs and
column three its length, returning the endpoints of the longest bond.

Targets must be distinct, cannot equal their criterion, and cannot be
criteria of other replacements. Chains are rejected. The selected row
still has to belong to the requested particle group/region. An empty
selection retains None and no owner for every replaced result. Absolute
extrema do not support replacement, following the source interface.

`reduce_values` does not infer topology or a group from local data. Supply
the already selected rows explicitly; local indices refer to that input.
Default max_rows=1000000 bounds those rows. `particle_reduce` defaults to
max_atoms=1000000 selected owners. Both default max_columns=1024. Inputs
and replacement pairs are consumed with finite bounds.

## Numerical conventions and source comparisons

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_reduce.rst),
[base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_reduce.cpp)
and [region implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_reduce_region.cpp).
No accelerator variants of these computes are present in the pinned tree.

Native extrema have no fixed magnitude cap. Compensated sums use exact
binary fractions when an intermediate signed sum overflows. Averages sum
before division when possible, preserving cancellation; exact fractions
handle a raw sum that overflows despite a finite mean. Mean squares form
divided terms with binary exponents, avoiding overflow of an individual
square before normalization. Subnormal square contributions use exact
fractions before rounding their combined result. Nonrepresentable requested
results raise ValueError; representable results retain ordinary rounding
limits.

The pinned source combine function lacks a minabs accumulation branch.
It returns 1e20 for global minabs and zero for region minabs, including
positive input magnitudes. Source min/max also use fixed +/-1e20 bounds.
The native functions calculate the actual extrema. Separate audits retain
these source results, raw-sum/square range losses and open-region selection
differences; they are excluded from matched-control errors.

```sh
PYTHONPATH=. python3 -m benchmarks.reductions --lmp /path/to/lmp \
  --out benchmarks/results/reductions
python3 examples/reductions.py --mode avesq
```

The [benchmark](../benchmarks/reductions.py) retains raw data, decks,
screens and [results](../benchmarks/results/reductions/results.json).
Controls cover scalar/vector/Boolean fields, finite representations,
groups, empty selections, fixed and moving regions, two dimensions,
tilted/unwrapped cells, explicit local bond rows and extremum replacements.
Independent exact binary-fraction checks include all ten modes. Twelve
point/sphere/body ensemble continuations reproduce selected IDs, reductions
and winning owners exactly after restart.
