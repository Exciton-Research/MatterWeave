# Analytic EDIP validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.edip \
  --lmp /path/to/lmp --out benchmarks/results/edip
```

`--potentials` optionally selects the directory containing Si.edip and
SiC.edip. Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
serial LAMMPS 13 Nov 2026. [results.json](results.json) retains 42 matched
analytic source controls, 402 frames, 74 independent checks, five source
convention audits, 24 native particle/bath controls and 54 exact continuations.

Cases retain source inputs, working data, potential files, dumps and
thermodynamic rows. Published files retain checksums. Continued cases
retain exact native midpoint checkpoints. Separate audits preserve the
older source's grid interpolation, the analytic source's endpoint buffer
and tiny-angle energy cancellation, with independent predictions. A
rescaled SI control records the effect of the absolute source buffer.

See [equations, conventions and measured errors](../../../docs/edip.md).
