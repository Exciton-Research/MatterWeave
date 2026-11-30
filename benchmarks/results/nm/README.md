# N-M and split-core validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.nm_pairs \
  --lmp /path/to/lmp --out benchmarks/results/nm
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 80 matched controls,
656 source frames, 220 independent 120-digit checks, 25 separate source
convention audits, 72 additional native particle/bath controls and
120 exact continuations. Raw inputs, data, dumps and thermo rows are
preserved. Continued cases retain native midpoint checkpoints.

Matched split cases use the canonical r0 and no shift. Separate audits
predict the source fixed-length LJ tail and core-only offset, and retain
the nonfinite equal-power source force. Nonfinite audit entries are
strings in valid JSON; original dumps remain unchanged. See the
[equations, differences and measured errors](../../../docs/nm-pairs.md).
