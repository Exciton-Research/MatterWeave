# Chunk kinetic validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/chunk-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and DOF](../../../docs/chunk-kinetics.md).

[results.json](results.json) retains 484 matched controls and 968 static
source frames, one separate source audit and twenty-two independent checks.
Largest global/per-chunk error divided by max(1,abs(native)) is 3.470e-17.
Raw decks, data, screens and native/source results remain available.

Controls compare global temperature and all six vector entries together
with every chunk's temperature, COM energy and internal energy. They cover
label zero, gaps, explicit empty chunks, groups, four particle shapes,
COM/partial/ramp biases, nondefault atom/chunk DOF and two dimensions.
Source atom variables supply assignments; compress=no and an exact chunk
limit preserve unoccupied rows. Native explicit chunk lists reproduce this
layout. Negative per-chunk DOF retain energy with temperature zero, while
the global contributing DOF remain valid.

Twenty deterministic 100-digit internal-energy calculations have largest
absolute error 4.441e-16. Two reciprocal mass/velocity checks retain unit
energy at masses 1e-200 and 1e200. Unit tests also verify closed energy
decomposition, boost invariance, ignored intrinsic spin, empty denominators
and bounded assignment/chunk iterators.

The separate range audit retains source scalar/per-chunk temperature and
COM-energy overflow from raw squared velocities at mass 1e-200 and speed
1e200. Native factored moments remain finite. The source global vector and
internal energies remain finite and match native exactly. Nonfinite source
JSON values are strings; raw source output is unchanged.
