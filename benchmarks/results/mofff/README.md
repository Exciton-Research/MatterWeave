# MOF-FF validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOFFF, MOLECULE
and KSPACE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mofff --lmp /path/to/lmp --out /tmp/mofff-results
```

[Results](results.json) retain 64 matched controls, 352 source frames,
60 exact native continuations and four additional source audit decks.
Coordinate/coefficient data, input decks, dumps, raw thermo and midpoint
checkpoints are retained. Raw source results are never overwritten.

| Observable | Maximum absolute raw difference |
| --- | ---: |
| Position | 8.00e-15 |
| Velocity | 8.42e-14 |
| Force | 4.58e-10 |
| Potential energy | 4.82e-14 |
| Pressure tensor | 1.15e-13 |

The Gaussian-long source uses `1.12837917` instead of `2/sqrt(pi)` in its
real-space force. The benchmark independently predicts this difference
and its virial. After that diagnostic reconstruction, remaining force
residual is `1.03e-13`, pressure residual `2.98e-16`. Raw maxima remain in
every control record. No source files, energies or trajectories are
modified to force agreement. Native differentiates the same energy it
reports.

Controls cover typed DSF/Ewald pairs, switched/unswitched dispersion,
charge smoothing, nonzero charges, NVE/NVT/NPT, distance scans through the
switches and cutoff tails, and combined cosine/endpoint angles. Native
has 36 additional point/sphere/body ensembles covering four baths,
including Langevin, all with exact continuation. Three NVE energy-drift
refinement series have ratios within `4.0000` to `4.0001`.

There are 192 independent 90-digit dispersion/Gaussian checks. Maximum
scaled dispersion error is `8.39e-16`; maximum absolute Gaussian error is
`1.23e-15`. Tests also check all Cartesian forces and all nine cell
changes, molecular exclusions, zero separation, primitive-cell images,
source imports and continuation after original files are deleted.

The separate endpoint smoothing audit finds source
`Fraw*S+Uraw*Sprime/r`, compared with the conservative derivative
`Fraw*S-Uraw*Sprime`. Raw Cartesian force difference `.0213366` is
reconstructed within `4.12e-14`, while energies agree within `2.03e-14`.
Three Gaussian-long special-pair audits show a force correction inside
the switch although its energy correction is outside. Raw differences
reach `.00409380`; their independent residuals are below `5.9e-16`.
Affected transition regions are not counted as matching source MD cases.

See [equations, input fields and source conventions](../../../docs/mofff.md).
