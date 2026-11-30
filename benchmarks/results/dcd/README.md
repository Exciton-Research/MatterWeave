# DCD trajectory validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-DUMP enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dcd --lmp /path/to/lmp --out /tmp/dcd-results
```

[Results](results.json) retain 42 source cases, 270 DCD frames and 42 exact
native midpoint checkpoint continuations. Each source folder includes a
portable `in.run`, molecular data, text dump, source/native DCD, thermo JSON
and native checkpoint. Four shifted-origin cases also retain their original
translated data files. No source code is changed.

Thirty-two cases cover orthogonal, tilted and partially periodic cells,
wrapped/unwrapped output, frequencies one/three, NVE/NVT and fully periodic
NPT. Four further cases cover nonzero source origins. Six ballistic cases
use zero pair forces and independently computed constant-velocity paths.

All 270 source/native coordinate records are byte identical. An independent
record decoder verifies the format and coordinate values separately from
the package reader. All six analytic ballistic checks reproduce source
float32 coordinates exactly. Reconstructed cell vectors and written cell
records differ by at most `1.78e-15`.

Native trajectories continue bitwise from all 42 midpoint checkpoints.
Native/source dynamic positions differ by at most `2.45e-11`, in triclinic
NPT where the existing symmetric piston splitting differs from the source.
That dynamic comparison is separate from the strict source-frame coordinate
byte comparisons. Other integrators agree within `9e-15`.

Unit tests additionally use independently assembled big/little-endian
files, degree-angle cells, missing cells, static metadata/templates,
malformed records and extension flags, overflow guards, exclusive output,
fixed CLI cadence, resumed/staged clocks, and input-file deletion before
checkpoint continuation. [Format and API conventions](../../../docs/dcd.md).
