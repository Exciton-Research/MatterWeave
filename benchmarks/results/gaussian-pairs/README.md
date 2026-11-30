# Gaussian pair validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with
EXTRA-PAIR and MOLECULE for the bonded-exclusion controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gaussian_pairs --lmp /path/to/lmp \
  --out /tmp/gaussian-pair-results
```

[Results](results.json) retain 91 source controls, 1,435 source frames and
108 exact continuations. Source directories contain portable `in.run`,
complete particle/coefficient data and dumps; trajectories also retain
thermodynamic JSON and native midpoint checkpoints. No source code is changed.

Seventy-two trajectories cover both Gaussian laws, all three mixing rules,
both source shift modes, diagonal/explicit cross assignments, fractional
molecular weights and NVE/NVT/NPT. Twelve more trajectories use uniform
unweighted laws. Two primitive-cell controls each compare one native
particle with 64 source particles. Four static controls verify zero/negative
decay, negative centers and signed integrals; a further control matches
the geometric occupancy count of four.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.33e-15 |
| Velocity | 6.25e-17 |
| Force | 2.00e-15 |
| Potential energy | 2.34e-15 |
| Kinetic energy | 1.74e-17 |
| Pressure component | 2.78e-17 |
| Cell vector | 0 |

Twenty-four independent radial energy/force checks agree within
`8.33e-17`, covering all three native shift modes. NVE refinement ratios
range from `3.99996` to `4.00000`. All 84 source trajectories and
24 additional native point/sphere/ellipsoid bath controls continue exactly.
Tests separately check all Cartesian/nine affine derivatives, bounded
overlaps, cusp rejection, high-precision underflow limits, translated
image exclusions, cutoff fallbacks and deleted-file protocol continuation.

[Equations, signed mixing, occupancy conventions and import](../../../docs/gaussian-pairs.md).
