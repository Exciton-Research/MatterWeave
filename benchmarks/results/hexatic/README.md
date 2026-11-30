# Hexatic bond-order validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS EXTRA-COMPUTE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.hexatic \
  --lmp /path/to/lmp --out benchmarks/results/hexatic
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. Raw input decks, atomic data, source compute dumps and
native values are retained. Two static source frames per control check
repeated invocation. A separate zero-projection audit retains nonfinite
source values in its original dump and native's clear error. Continued
cases retain midpoint checkpoints and per-frame complex components.

See [definitions and numerical conventions](../../../docs/hexatic.md).

[results.json](results.json) retains 250 matched controls, 500 static source
frames, 146 independent checks, one separate source audit and twelve
exact native continuations.
