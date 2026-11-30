# Snapshot structure validation archive

Reproduce from the MatterWeave repository with NumPy and a LAMMPS executable:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.structure \
  --lmp /path/to/lmp --out benchmarks/results/structure
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 44 matched controls,
88 source frames, ten independent geometry/normalization controls, two
separate source convention audits and twelve exact native continuations.
Raw input decks, atomic data, compute dumps, full-precision RDF files and
native values are preserved. Continued cases retain midpoint checkpoints
and per-frame analysis values.

Matched axes compare direction projectors because axis signs are
conventional. Source audits separately expose the reversed-type 2D RDF
coordination and the centrosymmetry axis search bound. Unassigned source
axes are recorded but are not correctness targets. See the
[equations and conventions](../../../docs/structure.md).

Each matched source control contains two static frames to check repeated
invocation. The separately listed native continuations use moving
trajectories and retain per-frame observables.
