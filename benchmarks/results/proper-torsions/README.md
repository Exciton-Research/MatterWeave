# Additional proper-torsion validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE
and EXTRA-MOLECULE packages:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dihedral_models --lmp /path/to/lmp \
  --out /tmp/proper-torsion-results
```

[Results](results.json) retain 63 source controls, 543 source frames and
102 exact continuations. Each source directory includes a portable
`in.run`, unchanged molecular coefficient data, atom dumps, raw
thermodynamic JSON and independently computed correction metadata.
Each dynamics control also includes a native midpoint checkpoint.
Copied source directories run independently; no source code is changed.

The six laws are multi/harmonic, nharmonic, quadratic, helix,
cosine/squared/restricted and cosine/shift/exp. Controls cover both
handednesses, imported source coefficients, five static angles per law,
NVE/NVT/NPT and exponential shapes `2,-3,-.0005,0,.0005`.

| Observable | Ordinary source branches | Small exponential branch, raw |
| --- | ---: | ---: |
| Position | 4.00e-15 | 1.38e-9 |
| Velocity | 9.37e-17 | 3.44e-7 |
| Force | 1.07e-14 | 4.30e-5 |
| Potential energy | 1.56e-15 | 1.49e-9 |
| Kinetic energy | 2.09e-17 | 5.35e-9 |
| Pressure component | 3.37e-18 | 2.21e-8 |
| Cell vector | 0 | 6.60e-13 |

For `abs(a)<.001`, source uses a truncated energy and an inconsistent
force expression. Three unchanged probes at the source energy minimum
with `Umin=.4`, `a=.0005` give source torque `5.00000000000444e-5`,
versus negative source-energy derivative zero at spacing `1e-5`.
Native uses the exact normalized exponential potential and its
derivative. Raw source discrepancies are retained above. Independent
same-coordinate corrections account for the source approximation and
torque expression, reducing energy differences below `1.67e-16` and
force differences below `1.36e-16` in that branch. This is not a claim
of raw source-force equivalence for small nonzero shapes.

Thirty independent manual energy and endpoint-work controls agree
within `1.78e-15`. Permanent tests also compare the exact exponential
law against 80-digit Decimal values through shape magnitudes `1000`,
test all Cartesian and nine affine derivatives, periodic molecular
images, arbitrary IDs/order and full chain reversal. They check
quadratic cusps, genuine restricted poles, removable limits, nearly
planar targets and constant-energy collinear chains explicitly.

Conservative NVE refinement ratios range from `3.98916` to `4.00007`.
All 30 matched dynamics controls and 72 additional point/sphere/ellipsoid
bath controls continue exactly, with deleted-file protocol tests as well.

[Equations, coefficient import, source differences and references](../../../docs/proper-torsions.md).
