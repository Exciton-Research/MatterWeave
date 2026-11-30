# Scheduled one-way gate validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [gate timing, volumes and phase](../../../docs/one-way.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.one_way \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/one-way
```

[results.json](results.json) records 428 directly matched unchanged-source
controls and 13268 frames. Ten geometries include blocks, planes, spheres,
capped cylinders, prisms, unions, exclusions, nested volumes and breathing
spheres/cylinders. Six directions, intervals one/three, free/accelerated
motion, translating/rotating children, selected groups, NVE/NVT and
selected-axis pressure control exercise the completed-step impulse.
Maximum force/velocity/position errors are 1.138e-15, 1.499e-15 and
1.422e-14. Cell entries agree exactly.
Eight paths additionally combine the gate with a velocity-dependent
collective torque drive. The initial frame is retained before any action.

Twenty-four independent piecewise ballistic/constant-acceleration paths
check all directions, both intervals and zero/nonzero acceleration. The
largest independent path error is 1.111e-16. The
single-particle pilot also matches the source's complete-kick velocity
exactly, distinguishing it from a drift-time reflection. Tests check
absolute-step scheduling, lazy pose evaluation, signed zero, closed
boundaries, periodic winding and pressure from the post-gate velocities.

Twenty-one triclinic source trajectories, 1491 frames, are explicitly
separate integration-consistency controls. Seven cases refine dt through
.002/.001/.0005 at fixed duration .06. The inherited native symmetric
cell/shear splitting differs from source integration at finite timestep;
the same discrepancy occurs with the gate disabled. Refinement ratios
range from 1.99799 to 1.99999. Source recomputes
its kinetic tensor. Differences shrink with timestep; they are not
hidden by loosening the matched-control tolerance. Earlier probes remain
under before-triclinic-splitting-isolation-*.

One volume-convention audit retains source velocities for an open block.
Source open-region match accepts all positions and flips the outside
owner as well; native keeps the underlying primitive volume. The observed
velocity difference is .6 and is excluded from matched totals.

There are 479 exact continuations: 428 matched source paths, 21 triclinic
consistency paths and 30 further native paths. The latter span points,
spheres and bodies across NVE/NVT/Langevin, all four full pressure modes
and selected-axis NPT; three plain-gate Langevin paths; active MDR memory;
dynamic charges; and a deleted-input NVE/NVT protocol with 26 frames.
Checks retain body orientation/spin, charge phase, contact memory,
cached pre-impulse forces, pressure, cell and ensemble state. The protocol
checkpoint is immediately after a scheduled reversal.

Inputs, source screens/dumps, native checkpoints and aggregate records
are retained. The pilot and convention/splitting probes do not increase
the directly matched totals. No parent LAMMPS source was modified.

Native protocol continuations were refreshed after correcting stage-local
clocks to absolute event, region and target clocks. Earlier native
checkpoint copies remain under before-absolute-protocol-clock. Nonaligned
stage-boundary regressions and a matched source timestep-change run are
recorded in the [scheduled heat archive](../heat-drive/README.md).
