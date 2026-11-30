# Bond-orientational validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.orientation \
  --lmp /path/to/lmp --out benchmarks/results/orientation
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 128 matched
controls, 256 source frames, independent Legendre/Gaunt/unit checks,
three separate source audits and twelve exact native continuations.
Raw inputs, data, compute dumps and native rows are preserved. Continued
cases retain midpoint checkpoints and per-frame observables.

Matched controls compare the explicit source_rows convention for raw W.
Connected counts use a separate component-only source compute. Audits
predict odd-degree W, shifted component offsets and the absolute
bond-length threshold. See [equations and differences](../../../docs/orientation.md).

Each matched source control contains two static frames to check repeated
invocation. The separately listed native continuations use moving
trajectories and retain per-frame observables.
