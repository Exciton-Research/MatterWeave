# Common-neighbor analysis validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.common_neighbors \
  --lmp /path/to/lmp --out benchmarks/results/common-neighbors
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 39 matched controls,
78 source frames, nine independent graph/crystal controls and twelve
exact native continuations. Raw inputs, data, source dumps and native
patterns/signatures are preserved. Continued cases retain midpoint
checkpoints and per-frame signatures.

Source force-neighbor cutoff is twice the analysis cutoff, with positive
skin, so ghost neighborhoods are complete. Source controls include
selected groups, strained crystals, primitive cells and noncrystal shells.
See [definitions and conventions](../../../docs/common-neighbors.md).

Each matched source control contains two static frames to check repeated
invocation. The separately listed native continuations use moving
trajectories and retain per-frame observables.
