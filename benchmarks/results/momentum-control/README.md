# Scheduled momentum correction validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and timing](../../../docs/momentum-control.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.momentum_control \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/momentum-control
```

[results.json](results.json) records 474 directly matched unchanged-source
controls and 19434 frames. Linear masks, angular removal, optional
rescaling, intervals one/three, equal/mixed masses, free/forced motion,
full/static/moving groups, NVE, energy-preserving NVT and selected-axis
NPT are covered. Maximum position/velocity/energy errors are 1.732e-14,
2.110e-15 and 1.610e-15; force and cell entries agree exactly. Thirty-two controls compare two native group/volume
controllers with source momentum/chunk for static and moving spatial
partitions. Two controls verify ordering with a one-way gate.

Fifty-six independent checks include 24 accelerated analytic center-of-mass
pulse trajectories with explicit removed-energy accounting, and 32 closed
rigid/radial velocity decompositions with optional energy restoration.

Six nonrescaled NVT trajectories, 846 frames, are separate integration
consistency controls. The source chain uses a cached temperature from
before the preceding momentum impulse; native uses current kinetic energy.
Both linear-only and linear/angular paths refine dt=.001/.0005/.00025
at fixed duration .06. Refinement ratios range from 1.9444 to 1.9732.
Differences decrease with timestep. Pilot source
decks and screens remain under pilot-* and do not increase matched totals.

There are 510 exact continuations: all 474 matched paths, six consistency
paths and 30 further native paths. The latter include point/sphere/body
NVE, NVT, Langevin and all pressure modes; three plain momentum-control
Langevin paths; active MDR memory; dynamic charges; and a deleted-input
two-stage protocol. Saved phases retain pre-impulse velocity-dependent
forces and full body/charge/history/ensemble state. No parent LAMMPS source
was modified.

Native protocol continuations were refreshed after correcting stage-local
clocks to absolute event, region and target clocks. Earlier native
checkpoint copies remain under before-absolute-protocol-clock. Nonaligned
stage-boundary regressions and a matched source timestep-change run are
recorded in the [scheduled heat archive](../heat-drive/README.md).
