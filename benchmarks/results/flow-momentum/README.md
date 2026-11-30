# Constant-flow momentum validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [ordered force, mass and work conventions](../../../docs/flow-momentum.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.flow_momentum \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/flow-momentum
```

[results.json](results.json) records 340 unchanged-source controls and
13940 matched frames. The main 336 controls span all seven active direction
combinations, equal/unequal masses, full/half groups, constant per-owner
forces, common acceleration, electric fields, optional harmonic bonds and
NVE/NVT. Four additional two/six-owner paths check selected groups and
forces deliberately placed after the constraint. Source correction-force
vectors are compared with the measured native force change as well as
forces, energy, positions, velocities, pressure and box lengths.
Largest force/energy/applied-force errors are 1.635e-17, 2.221e-16 and
2.776e-17. Positions and cell lengths agree exactly.

Sixteen independent 100-digit force projections include the all-disabled
choice and two group selections. Eight constant-force analytic trajectories
check the full quadratic position path and mechanical energy change
against the integrated flow-correction power. The 100-digit projections
agree exactly; maximum trajectory/work errors are 7.994e-15/2.279e-15.
Tests additionally verify
selected momentum and mass-center motion, extreme mass fractions,
overflowing bare totals, finite power after dimensional cancellation,
preserved intrinsic torques and all preceding energy/virial metadata.

Two zero-step force snapshots retain actual source nonfinite outputs:
tiny group masses overflow the acceleration, and large groups overflow
both force and mass totals. Native dimensional products retain exactly
zero corrected forces. These are snapshot audits rather than finite-time
trajectories and do not increase matched-frame totals. Source inputs,
screens, dumps and native comparisons are retained.

All 353 continuations are exact: 340 matrix trajectories, twelve further
point/sphere/body NVE/NVT/Langevin/selected-axis NPT paths and a deleted-input
NVE/NVT protocol. The 26-frame protocol retains force ordering, charges,
all phase caches, energy, pressure and ensemble state across its stage
change. The shared continuation checks also compare body quaternions and
angular momenta. No parent LAMMPS source was changed.

The correction conserves force-driven group momentum. Separate thermostat
or integration impulses can still change it. No source work-counter
emulation, pressure-drop profile correction, dynamic group membership or
distributed/accelerated execution is claimed.
