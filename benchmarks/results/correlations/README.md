# Displacement and correlation validation archive

Reproduce with NumPy and serial LAMMPS containing EXTRA-COMPUTE and EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.correlations \
  --lmp /path/to/lmp --out benchmarks/results/correlations
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source differences](../../../docs/correlations.md).

[results.json](results.json) records 36 source controls, 324 trajectory
frames, sixteen independent 100-digit checks and twelve exact native
continuations. Source NVE/NVT/NPT trajectories supply the snapshots used
to compare displacement, MSD, moving non-Gaussian moments and VACF. They
cover orthogonal/skew/unwrapped geometry, groups, unequal masses and COM
drift removal. Raw inputs, screen output, complete per-particle dumps,
thermo columns and native results are retained.

Maximum matched errors are 1.78e-15 for displacement, 2.14e-16 for MSD,
1.56e-11 for the dimensionless non-Gaussian parameter and 4.34e-19 for
VACF. The moment ratio is sensitive to coordinate roundoff at small
displacements. Initial non-Gaussian ratios are separately audited: eighteen
source cases are nonfinite and eighteen give finite ratios of negligible
roundoff residuals. Native compares the reference snapshot to itself and
returns zero at that origin.

Running averages are separate audits. Source counts its initial constructor
reference as a sample; orthogonal averages agree with an explicitly seeded
native tracker. Its triclinic branch updates y and z from x, producing
differences as large as 1395 from the documented native average. An
independent recurrence predicts all original source averages to 4.55e-13.
These source outputs remain visible in their original trajectory columns.

Native point, sphere and body cases in NVE, NVT, NPT and Langevin compare
all observables after midpoint trajectory restart. Each saves a separate
JSON running reference with its full sample count. Restored running
averages and reference data agree exactly through every subsequent sample.
