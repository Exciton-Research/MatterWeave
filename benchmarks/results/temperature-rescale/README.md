# Scheduled thermal rescaling validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and energy diagnostics](../../../docs/temperature-rescale.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.temperature_rescale \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/temperature-rescale
```

[results.json](results.json) records 588 directly matched unchanged-source
controls and 25284 frames. Lab, COM-preserving and partial xz/y thermal
fields span constant/ramped/expression targets, fractions .25/1,
intervals one/three, equal/mixed masses, full/static/moving groups and
free/forced motion. Finite dead bands and eight inactive-window controls
exercise conditional scaling. Four controls reverse the written order
with momentum correction and one-way gates.

Maximum position/velocity/kinetic-energy errors are 2.665e-15, 1.444e-15
and 2.221e-15. Force entries agree exactly. The maximum pressure error is
5.205e-18. An independent scalar completed-step replay records every action
and agrees with every array trajectory exactly. Summed native action energy
agrees with the source fix's cumulative energy output within 1.843e-14.
This sum is a benchmark observation; no running heat ledger is stored in
native State or checkpoints.

Twenty-six independent checks include 24 closed piecewise free-particle
thermal pulse paths with explicit heat accounting, and two finite extreme
temperature ratios. Maximum path/energy errors are 7.772e-16 and 2.082e-16.
Two separate actual source audits record infinity and zero temperature
when target/current overflows or underflows before its square root.
Native reaches the finite requested temperatures, using an exponent-based
factor. These snapshots are excluded from matched totals.

There are 620 exact continuations: 588 matched trajectories, two native
extreme-ratio paths and 30 further native paths. The latter span
point/sphere/body NVE, NVT, Langevin and all pressure modes; three plain
rescaler Langevin paths; active MDR memory; dynamic charge phase; and a
deleted-input two-stage ramp protocol. Checkpoints immediately after a
thermal impulse retain cached velocity-dependent forces, full body and
charge state, contact memory, pressure and bath/piston state.

The Source temperature-rescaling fix is not itself an integrator. Source
controls combine it with NVE and explicitly recount dynamic-group degrees
of freedom. Native combined-bath continuation checks establish the stored
phase, without claiming that applying two baths defines one equilibrium
thermostat. The source's stale chain-temperature behavior after a kinetic
impulse remains documented in the momentum-control archive.

All source decks, data, screens/dumps, native checkpoints and aggregate
records remain in this directory. No parent LAMMPS source was modified.

Native protocol continuations were refreshed after correcting stage-local
clocks to absolute event, region and target clocks. Earlier native
checkpoint copies remain under before-absolute-protocol-clock. Nonaligned
stage-boundary regressions and a matched source timestep-change run are
recorded in the [scheduled heat archive](../heat-drive/README.md).
