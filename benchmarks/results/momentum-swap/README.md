# Muller-Plathe momentum-exchange validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.momentum_swap \
  --lmp /path/to/lmp --out benchmarks/results/momentum-swap
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/momentum-swap.md).

[results.json](results.json) retains 1801 matched controls and 6290 source
frames, six separate audits, thirty-eight independent checks and twelve
exact native ensemble continuations. Largest source error divided by
max(1,abs(native)) is 2.866e-16 across positions, selected-component
velocities and cumulative momentum transfers. Raw inputs, data, dumps,
screens, source tallies and complete native events remain available.

The matrix covers point/sphere/body/mixed particles, every distinct
velocity/slab axis combination, four/eight bins, whole/subset groups,
one/two pairs, true unbounded and two finite target ranks, intervals
one/three and two/three dimensions. Additional controls cover periodic
winding, nonperiodic cells and empty groups. The 384 driven LJ trajectories
sample cumulative source tallies on exchange steps, as required by the
source. Native compares those same frames. Finite-body rotation is outside
these center-trajectory comparisons. Source planar height is one, native
height eight for its cutoff guard; pressures/volumes are not compared.

Thirty-six random 100-digit component formulas agree within 3.553e-15
absolute error. Largest stored-velocity energy and momentum residuals are
4.048e-15 and 6.853e-15. Closed masses one/one exchange x components
3/-1 and transfer exactly -4 momentum units into the low owner. Masses
one/three reflect them to -3/+1, transferring exactly -6 units. Other
components remain unchanged and both conservation residuals are zero.

Separate audits retain source zero velocity mapping to its 1e10 missing
candidate sentinel, overflowing pair mass, overflowing weighted momenta,
finite 1e10 ranking for its INF target, large finite target subtraction
losing all ordering, and a finite target with valid distance exactly
1e10 also being skipped. Native lists, true unbounded ranking, exact
finite-target distances and dimensional reflection retain finite results.
The unequal extreme-mass weighted-momentum case records measured residuals:
the larger owner's velocity correction is below representable precision,
so its measured transfer is zero even though the smaller owner changes.
The archive does not equate that rounded update with exact conservation.
Nonfinite source JSON values are strings.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories reproduce pairs,
corrected velocities and diagnostics after exact continuation, using the
current restored NPT cell. Event configuration and cumulative tallies are
caller-owned; these snapshot checks install no scheduler or accumulator.
