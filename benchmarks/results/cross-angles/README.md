# Bond-angle cross validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), YAFF enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cross_angles --lmp /path/to/lmp --out /tmp/cross-angle-results
```

[Results](results.json) retain 56 matched source controls, 272 source frames
and 30 exact native continuations. Portable source decks, molecular
coefficients, data and dumps are retained. Dynamic cases additionally
retain thermo JSON and midpoint checkpoints. A separate small-sine audit
retains three unchanged source decks.

Six profiles isolate bond-bond and each bond-angle term, combine signed
coefficients, and reverse endpoints with their parameter roles. Eighteen
dynamics cases cover NVE/NVT/NPT. Thirty-six scans vary both lengths and
angles, with two additional collinear pure bond-bond checks. Twelve native
point/sphere/body ensembles also include Langevin. All dynamic controls
continue bitwise.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 2.23e-15 |
| Velocity | 5.90e-17 |
| Force | 1.52e-15 |
| Energy | 1.84e-16 |
| Kinetic energy | 9.55e-18 |
| Pressure component | 1.62e-18 |
| Cell vector | 0 |

One hundred eight independent energy/radial/angular-work checks agree within
`1.12e-16` absolute error. NVE refinement ratios are `4.0000097` and
`4.0000069`. Tests also compare the complete interaction with Class II cross
terms, verify isotropic and all-nine affine work, preserve ordered endpoints,
and continue protocols after deleting source files in both JSON forms.

The small-sine audit has source work `-.000499999999996` versus negative
energy derivative `-.0500043902119`. Native work `-.05` agrees with its
energy derivative within `2.64e-11`. This audit is separate from matched
controls, which require no corrections. No source code is changed.
[Model and import conventions](../../../docs/cross-angles.md).
