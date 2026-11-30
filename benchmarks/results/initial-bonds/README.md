# Initial-length bond validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE and
EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.initial_bonds --lmp /path/to/lmp --out /tmp/initial-bond-results
```

[Results](results.json) retain 32 matched source controls, 272 source
frames and 32 exact native continuations. Data files, decks, dumps, raw
thermo, captured reference lengths and midpoint checkpoints are retained.
Matched comparisons apply no force, energy or pressure correction.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 2.67e-15 |
| Force | 2.22e-15 |
| Potential energy | 4.34e-16 |
| Pressure tensor | 3.15e-18 |

Ordinary, signed and separately typed stiffness profiles first capture
initial lengths, then start from undeformed or displaced geometry.
NVE/NVT/NPT, four displacement scans, wound coordinates and different
initial lengths of a shared type are covered. Twelve additional native
point/sphere/body ensembles include Langevin. Eighteen independent
energy/force sums verify the captured-reference law. NVE energy drift
ratios approach four under timestep halving.

One additional unchanged source deck captures a boundary bond of length
one before a 10-percent cell contraction. Source remaps its stored initial
positions using the current cell, changing its reference to zero and
giving energy `.32399999999999896`. Native fixed reference remains one,
giving `.004000000000000114`. Both are independently reconstructed;
source bias is not hidden in matched controls. See
[capture and restart conventions](../../../docs/initial-bonds.md).
