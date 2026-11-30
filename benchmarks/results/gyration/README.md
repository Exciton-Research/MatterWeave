# Mass center and gyration validation archive

Reproduce with NumPy and serial LAMMPS containing EXTRA-COMPUTE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.gyration \
  --lmp /path/to/lmp --out benchmarks/results/gyration
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/gyration.md).

[results.json](results.json) retains 28 matched controls, 56 static source
frames, 24 independent checks, five separate audits and twelve exact
continuations. Static inputs run one step without integration to check
repeated invocation. Data declares individual masses through distinct
atomic types and preserves unwrapped positions through source image flags.
Raw input decks, screen output, source arrays and native values remain
available. JSON encodes nonfinite source values as strings.

Controls compare mass centers and center velocities, scalar radius, six
Cartesian moments, descending principal moments and three shape measures.
They include axis clouds, small principal values, unequal masses, groups,
skew cells and explicit periodic translations. Independent random-cloud
moments use 100-digit arithmetic; NumPy independently checks the symmetric
eigenvalues. Axis clouds have closed principal values.

Audits retain source undefined anisotropy for empty, singleton and
coincident groups, plus underflow/overflow of squared principal values at
length scales 1e-100 and 1e100. Native reports zero for zero-size groups
and 0.25 for the scaled anisotropic cloud. Other audit moments agree within
roundoff relative to the corresponding center, tensor or shape scale;
tiny Cartesian cross residues can carry large absolute units at 1e100.

Continued point, sphere and body cases cover NVE, NVT, NPT and Langevin.
All-group and subgroup gyration values and center velocities agree exactly
after midpoint checkpoint continuation.
