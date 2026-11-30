# Live-diameter LJ validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.sphere_lj \
  --lmp /path/to/lmp --out benchmarks/results/sphere-lj
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) records 72 matched source
controls, 792 frames, 194 independent analytic checks, 24 additional
native sphere/bath controls and 84 exact continuations.

Each source case retains its sphere data, input deck, dump and
thermodynamic rows. Continued cases retain an exact native midpoint
checkpoint. Source energies and forces are compared directly. Native
force shift and extreme unit-scale checks are independent controls.
See [equations, conventions and measured errors](../../../docs/sphere-lj.md).
