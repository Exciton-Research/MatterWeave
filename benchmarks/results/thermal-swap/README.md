# Muller-Plathe thermal-exchange validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.thermal_swap \
  --lmp /path/to/lmp --out benchmarks/results/thermal-swap
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/thermal-swap.md).

[results.json](results.json) retains 522 matched controls and 1716 source
frames, four separate audits, thirty-eight independent checks and twelve
exact native ensemble continuations. Largest source discrepancy divided
by max(1,abs(native)) is 3.331e-16 across positions, velocities and cumulative
energy transfers. Inputs, particle data, full-precision dumps/screens,
source tallies and complete native events remain available.

The matrix covers point/sphere/body/mixed particles, all slab axes, four/
eight bins, whole/subset groups, one/two/over-requested pairs, intervals
one/three, planar dynamics, periodic/nonperiodic cells and wrapped input.
Snapshot controls isolate exchange without integration. Ninety-six driven
LJ trajectories integrate centers and repeatedly exchange velocities.
Their cumulative source tallies are sampled only at exchange steps,
matching source availability. Native sampling uses the same frames.
Finite-body rotation is outside those source trajectory comparisons.
Source planar height is one and native height is eight for its cutoff
guard; pressures/volumes are not compared. An equal-energy inactive case
checks final velocities without asserting identical source tie IDs.

Thirty-six random 100-digit formulas match reflected velocities and
measured transfers within 3.553e-15 absolute error. Their largest kinetic
and momentum residuals are 3.359e-15 and 6.731e-15. Closed equal masses
exchange velocities (3,0,0)/(0,0,0) and transfer exactly 4.5 units. Closed
masses one/three reflect to (-1.5,0,0)/(1.5,0,0) and transfer exactly 3.375.
Both conserve kinetic energy and momentum exactly.

Four separate audits retain source skipping a valid cold candidate at
its 1e10 missing-owner sentinel, pair-mass overflow, raw-square overflow
and center/transfer loss at a 2**53 common velocity boost. Native finite
reflections and measured differences survive each case. Nonfinite source
JSON values are strings. Native tie order is ascending ID; source local/
rank insertion order can differ. Source inputs/data/screens from earlier
failed trajectory queries are superseded by the matching final decks;
source cumulative values cannot be queried at intervening steps.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories reproduce selected
pairs, corrected velocities and diagnostics after exact continuation.
The current restored NPT cell participates in slab selection. Event
configuration and any cumulative tally are caller-owned; trajectory
checkpoints do not install a separate exchange scheduler or accumulator.
