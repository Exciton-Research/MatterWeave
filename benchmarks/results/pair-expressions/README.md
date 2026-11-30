# Custom pair expression validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with LEPTON
and MOLECULE for the bonded-exclusion controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.pair_expression --lmp /path/to/lmp \
  --out /tmp/pair-expression-results
```

[Results](results.json) retain 25 controls, 409 source frames and
48 exact continuations. Each source directory has a portable `in.run`,
complete coefficient data, atom dump and thermodynamic JSON. Dynamics
directories also include native midpoint checkpoints. Copied decks run
independently; no source code is changed.

The 24 dynamics controls cover uniform/typed expressions, unshifted and
energy-shifted laws, unweighted/fractional molecular weights and
NVE/NVT/NPT. Source and native consume the same explicit PairIJ table.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 5.21e-17 |
| Force | 7.22e-16 |
| Potential energy | 5.00e-16 |
| Kinetic energy | 9.55e-18 |
| Pressure component | 5.83e-19 |
| Cell vector | 0 |

A primitive one-particle cell is compared with 64 explicit source
particles. Energy differs within `5.00e-16`, residual source force
within `6.94e-17` and pressure within `5.21e-18`.

Twenty-seven independent radial energy/force checks include Morse,
screened inverse-distance and cosine laws under all three native
shift modes, agreeing within `2.23e-16`. Conservative NVE refinement
ratios range from `3.99802` to `4.00002`. All 24 source trajectories
and 24 additional point/sphere/ellipsoid bath controls continue exactly.
Tests additionally check all Cartesian/nine affine derivatives, image
exclusions, domains, smooth overlaps, quoted imports, fallback cutoffs
and deleted-file protocol continuation.

[Syntax, typed assignments, source conventions and import](../../../docs/pair-expressions.md).
