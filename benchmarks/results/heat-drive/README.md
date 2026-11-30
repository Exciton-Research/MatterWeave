# Scheduled HEX validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and clocks](../../../docs/heat-drive.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.heat_drive \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/heat-drive
```

[results.json](results.json) records 589 directly matched unchanged-source
controls and 25298 frames. Six fields include signed scalar/step-dependent
rates and uniform/varying particle rates. Material, charge, position,
velocity, ID and step inputs use current particle data. Intervals one/three,
equal/mixed masses, full/static/moving region selections, free/forced
motion, boosts and dt=.001/.003 span 576 trajectories. Eight additional
controls use two-dimensional thermal motion; source area-normalized
pressure is compared with native volume-normalized pressure times Lz.
Four controls reverse written order with momentum/temperature correction.
One two-stage source run changes dt across an incomplete event interval.

Maximum position/velocity/kinetic-energy errors are 2.665e-15, 5.066e-15
and 6.884e-15; force entries agree exactly. Maximum pressure error is
9.108e-18. Last scalar/mean-particle scale errors are at most 5.552e-16.
Force-only scalar replay plus explicit action records agrees with every
array trajectory exactly. Eighteen independent closed free-particle heat
paths verify scalar and constant-particle rates, heating/cooling, three
intervals, momentum and energy; maximum path/energy errors are 2.221e-16
and 1.874e-16.

There are 619 exact continuations: 589 matched source trajectories and
30 further native paths. The latter cover points/spheres/bodies across
NVE, NVT, Langevin and all pressure modes, plain heat/Langevin paths,
active MDR memory, dynamic charge-dependent particle heat and a deleted
input with a changing-timestep protocol. The explicit source protocol
also checks three saved phases: after the first action, at the new stage's
initial frame, and after the first action in that stage.

The active-timestep protocol uses five steps at .001 then seven at .002,
with every=3 and rate=.1. Actions at absolute steps 3,6,9,12 request .0021
total heat, matching the source's event-time timestep convention. Tests
separately compare all four scheduled velocity operations with a serial
absolute-clock oracle, including moving volumes and target expressions.

The first two-dimensional setup failed before integration because its
source z bounds did not straddle zero; that deck and screen remain under
before-centered-two-dimensional-box. Corrected two-dimensional decks use
-5/5 z bounds and native/source temperatures retain their respective
three-/two-dimensional measurement conventions; velocity, energy and
converted pressure are compared directly.

All raw source inputs/screens/dumps and native checkpoints remain here.
Snapshot finite-range and atom-style convention audits remain in the
linked scalar/particle heat archives. No parent LAMMPS source was modified.
