# Slater Ewald validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR,
KSPACE and MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.slater_ewald --lmp /path/to/lmp --out /tmp/slater-ewald-results
```

[Results](results.json) retain 53 source cases, 377 frames, 63 exact native
continuations and a separate overlap audit. Raw decks, data, dumps, thermo,
midpoint checkpoints and per-frame source arithmetic predictions are included.

| Observable | Raw maximum difference | Residual after independent source prediction |
| --- | ---: | ---: |
| Potential energy | 1.04e-8 | 8.60e-16 |
| Force | 4.94e-8 | 1.58e-15 |
| Pressure tensor | .00937482629 | 8.91e-16 |

The energy/force prediction reconstructs source's erfc polynomial and
rounded Gaussian force prefactor; native uses library erfc and analytic
forces. Charged source Ewald includes background energy but omits its
volume derivative from global virial. The pressure prediction includes
that analytic diagonal difference. No native force is adjusted to imitate
source arithmetic. Both raw differences and prediction residuals are retained.

Controls include three decay lengths, two dielectrics, fractional/full/zero
Coulomb exclusions with different LJ weights, NVE/NVT/NPT, ignored source
shifting, charged backgrounds and complete primitive image cells.
Thirty-six native point/sphere/body controls across four baths continue
exactly. Three NVE refinement series have drift ratios `3.99998` to `4.0010`.

There are 145 independent high-precision real-kernel controls, including
finite overlap and small real tails; maximum relative error is `1.49e-14`.
Tests also reconstruct the model from point Ewald plus independent Slater
corrections, sum a primitive lattice, check image-specific molecular weights,
differentiate Cartesian forces/all nine cell changes, and continue staged
JSON runs after the original input is deleted.

In the separate overlap audit source energy is infinite and forces NaN;
native energy `-.04`, zero forces and zero virial agree with the analytic
finite-core result within `6.94e-18`. Nonfinite values are strings in JSON
and remain unchanged in raw dumps.

See [equations, boundary conventions and source differences](../../../docs/slater-ewald.md).
