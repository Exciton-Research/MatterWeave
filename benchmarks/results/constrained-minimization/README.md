# Exact-distance relaxation and source restraint limits

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.constraint_minimization --lmp /path/to/lmp --out /tmp/constrained-minimization
python3 -m unittest tests.test_constraint_minimization -v
```

[results.json](results.json) records three analytic native dimer minima and
12 restraint controls in unchanged serial LAMMPS RIGID, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
Source uses K=10/100/1000/10000 with each previous source minimum as the
next starting state. Archived input/data/final-dump/output files reproduce
the controls without using native minimized coordinates.

Native energy error is at most 2.19e-14 and projected force norm 9.04e-11.
Source solutions agree with the independent harmonic-restraint formulas
within 6.00e-14 in distance, 3.34e-16 in energy and 6.33e-15 in direction.
The source energy approaches the exact constrained minimum as `1/K`.
All three native relax-then-dynamics checkpoint continuations are exact.

Tests verify a rigid triangle's known optimal orientation, unchanged
velocities/cell/step, mass-independent relaxation, accepted move bounds,
dependent constraints and input-independent staged continuation. Direct CLI
execution also successfully relaxes before producing constrained MD frames.
[Projection, force norm and scope](../../../docs/constrained-minimization.md).
