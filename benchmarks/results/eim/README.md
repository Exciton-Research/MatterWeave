# Embedded-ion validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.eim \
  --lmp /path/to/lmp --out benchmarks/results/eim
```

`--potentials` optionally selects the directory containing ffield.eim.
Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 40 matched source
controls, 472 frames, 180 high-precision checks, two convention audits,
48 additional native particle/bath controls and 84 exact continuations.

Cases retain atomic data, source inputs, potential files, dumps and
thermodynamic rows. Published-file cases retain checksums and inferred
native charges. Continued cases retain exact native midpoint checkpoints.
Independent checks cover analytic functions and full charge/force chains;
grid refinements compare both pair kinds against the high-precision laws.
Audits preserve the source spline charge tail and flat-core overlap.
Nonfinite source audit entries are strings in valid JSON; raw dumps remain
unchanged. See [equations and measured errors](../../../docs/eim.md).
