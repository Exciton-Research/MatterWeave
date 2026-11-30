# Connectivity validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.connectivity \
  --lmp /path/to/lmp --out benchmarks/results/connectivity
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 132 matched
controls, 264 source frames, 44 independent traversal/unit/ID checks and
twelve exact native continuations. Raw inputs, atomic data, compute dumps
and native labels are preserved. Continued cases retain midpoint
checkpoints and per-frame labels.

Matched cases use positive native/source IDs and convert native None to
source zero. Independent checks additionally cover native ID zero and
IDs above 2^60. See [definitions and source conventions](../../../docs/connectivity.md).

Each matched source control contains two static frames to check repeated
invocation. The separately listed native continuations use moving
trajectories and retain per-frame observables.
