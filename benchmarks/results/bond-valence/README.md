# Bond-valence validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.bond_valence \
  --lmp /path/to/lmp --out benchmarks/results/bond-valence
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 64 matched
controls, 424 frames, 362 independent high-precision checks, eight
force-power audits, 24 native particle/bath cases and 54 exact continuations.
Cases retain source decks, data, dumps and thermodynamic values. Continued
cases retain exact native midpoint checkpoints. Imported cases retain the
original coefficient data as well as the source's working data file.

Matched controls use power two. Separate audits record the source's
unchanged quadratic energy and power/2 force multiplier, retaining raw
results and independent predictions. Native requires power two to keep
the force consistent with the energy. See
[equations and measured errors](../../../docs/bond-valence.md).
