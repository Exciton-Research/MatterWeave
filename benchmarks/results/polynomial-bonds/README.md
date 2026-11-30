# Polynomial bond validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE and
EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.polynomial_bonds --lmp /path/to/lmp --out /tmp/polynomial-bond-results
```

[Results](results.json) retain 64 matched controls, 280 source frames and
42 exact native continuations. Data files, decks, dumps, raw thermo JSON
and dynamic midpoint checkpoints are retained. Matched comparisons apply
no energy, force or pressure correction.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.11e-15 |
| Force | 1.09e-14 |
| Potential energy | 1.78e-15 |
| Pressure tensor | 1.39e-17 |

Six profiles cover positive/signed GROMOS coefficients, negative reference
lengths, combined quartic/exponential terms, disabled exponential terms
and a signed growing exponential. Each covers NVE/NVT/NPT and seven
distance scans. Additional controls cover wound bonds and stationary
overlaps. Twenty-four native point/sphere/body ensembles include Langevin.
Native NVE drift ratios approach four for both models.

Sixty 100-digit independent energy/force checks cover overlap through
extended bonds, including adjacent floating-point equilibrium lengths;
maximum absolute difference is `1.78e-15`. Tests additionally check the
Class II/GROMOS identity, harmonic limit, every Cartesian and affine
derivative, coefficient import and deleted-file continuation.

Two additional raw source decks audit exponential underflow and a
nonstationary overlap. Source returns zero at A=`1e300`, B=1, r=800;
native `3.6678745841776e-48` has `2.37e-14` relative error against a
100-digit exponential. At the nonstationary overlap source force is zero
although the radial derivative is nonzero; native rejects the undefined
Cartesian force. See [input conventions](../../../docs/polynomial-bonds.md).
