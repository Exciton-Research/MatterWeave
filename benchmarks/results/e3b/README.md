# E3B correction validation archive

Reproduce from the MatterWeave repository with NumPy and a LAMMPS build
containing EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.e3b \
  --lmp /path/to/lmp --out benchmarks/results/e3b
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`, serial
LAMMPS 13 Nov 2026. [results.json](results.json) records 79 matched source
controls, 691 frames, 49 independent high-precision energy checks, 12
additional native particle/bath controls and 63 exact continuations.
Each source case retains its data file, input, dump and thermodynamic rows.
Static cases also retain all four source component energies. Continued
cases retain the exact native midpoint checkpoint.

Matched cases use enough neighbor skin to include active dangling-hydrogen
contacts. A separate audit retains the smaller default source reach,
complete native result and independently predicted source energy. No
source correction is applied to the matched controls. Presets retain the
literal source unit factors and report dimensionless energy, force and
virial errors along with raw component values.

See [equations, conventions and measured errors](../../../docs/e3b.md).
