# Chunk reduction and spreading validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_values \
  --lmp /path/to/lmp --out benchmarks/results/chunk-values
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and empty-value conventions](../../../docs/chunk-values.md).

[results.json](results.json) retains 320 matched controls and 960 static
source frames, five separate audits, thirteen independent checks and twelve
exact native ensemble continuations. All compared source reduction values
and per-owner spread fields match exactly. Raw decks, data, screens,
per-owner dumps and native/source results remain available.

Controls cover scalar/vector/Boolean inputs, sum/min/max and one-sample
mean, four particle representations, groups, label zero, gaps, empty chunks,
independent receiving groups and two dimensions. Defined rows are compared
directly. Native undefined empty rows are None; source empty min/max
sentinels or mean zeros are checked against their documented convention.
Spreading comparisons use numerical defaults and include every owner.

Source means use fix ave/chunk with one sample, norm=all and ave=one.
Its count column precedes its data columns. Sum/min/max use reduce/chunk;
both compute and fix sources are then exercised by chunk/spread/atom.

Independent closed reductions and the mean-spread sum identity have largest
absolute error 1.111e-16. The latter allows two adjacent-float spacings
because rounded stored means are copied to multiple owners.

Audits retain source min/max clipping beyond fixed +/-1e20 initial bounds,
sum overflow before signed cancellation, mean overflow before normalization,
and empty minima spread as 1e20. Native uses actual extrema, finite sums
and means, undefined empty statistics and explicit numeric defaults.
Nonfinite source JSON entries are strings; raw output is unchanged.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations compare all modes
and spread fields exactly, including selected groups and extra empty chunks.
These data observations do not change the integrated trajectories.
