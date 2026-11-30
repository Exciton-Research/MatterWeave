# Selected kinetic analysis validation archive

Reproduce with NumPy and serial LAMMPS containing MOLECULE, ASPHERE and RIGID:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.kinetic_analysis \
  --lmp /path/to/lmp --out benchmarks/results/kinetic-analysis
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/kinetic-analysis.md).

[results.json](results.json) retains 659 matched controls, 1318 static source
frames, two separate source audits, 145 independent checks and twelve exact
native continuations. Static inputs run one step without integration.
Raw data, input decks, screen output, source temperatures/tensors and
native thermal velocities and normalization metadata remain available.
The largest matched error divided by max(1,abs(native)) is 1.735e-18;
the largest absolute discrepancy from literal 100-digit moments is
7.106e-15.

Controls cover laboratory, COM and all eight partial-component choices,
default and zero extra degrees of freedom, all/partial/single/empty groups,
point/sphere/ellipsoid/mixed states, orthogonal/skew cells and two-dimensional
observations. Four actual source SHAKE controls independently check the
distribution of two bond constraints across active velocity directions.

Source range audits use mass/speed 1e-200/1e200 and 1e200/1e-200. Source
scalar temperature becomes infinity or zero from squaring velocity first,
while its tensor remains finite and matches native exactly. Native also
keeps the scalar temperatures 2e200 and 2e-200 finite. The KOKKOS scalar
variants contain the same multiplication order. Audits are excluded from
the matched finite-control statistic.

Independent moments use random masses, explicit streaming velocities,
COM removal, partial components and selected groups in 100-digit arithmetic.
A closed two-mass fixture verifies energy, tensor order and the one-half
factor. Twelve point/sphere/body trajectories in NVE, NVT, NPT and Langevin
reproduce every selected kinetic field exactly after midpoint continuation.
