# Vashishta validation archive

Reproduce from the MatterWeave repository with NumPy and LAMMPS MANYBODY:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.vashishta \
  --lmp /path/to/lmp --out benchmarks/results/vashishta
```

`--potentials` optionally selects the directory of source potential files.
Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) retains 45 matched source
controls, 405 frames, 668 high-precision independent checks, 24 additional
native particle/bath controls and 54 exact continuations.

Each case retains its source input, working data, potential file, dump
and thermodynamic rows. Continued controls retain exact native midpoint
checkpoints. Published-file cases retain all five original potential
files, SHA-256 checksums and explicit metal-unit Coulomb conversion.
Energy, force and virial comparisons use raw source results.

See [equations, unit conventions and measured errors](../../../docs/vashishta.md).
