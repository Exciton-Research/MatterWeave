# SPICA validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), CG-SPICA,
MOLECULE and KSPACE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.spica --lmp /path/to/lmp --out /tmp/spica-results
```

[Results](results.json) retain 124 matched controls, 628 source frames and
66 exact native continuations. Source decks, coefficient/data files, dumps,
thermo JSON, midpoint checkpoints and charged erfc corrections are retained.
The [feature documentation](../../../docs/spica.md) describes input units,
unfolded angle paths and intentional source convention differences.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.47e-14 |
| Force | 2.56e-13 |
| Potential energy | 1.76e-14 |
| Pressure tensor | 7.98e-16 |

Charged force/energy/pressure differences subtract the independently
calculated source polynomial-erfc bias. All other controls use raw source
values. The source reciprocal sum is converged at cutoff 12; native keeps
its established reciprocal cube. A separate cutoff-5 audit reconstructs
the sphere/cube difference with 408 additional independent reciprocal modes.

Controls cover four pair forms and mixed types, all repulsive cores,
scales zero/one, angle scans, NVE/NVT/NPT, pair cutoff edges, 125-image pair
systems, repulsive minima, a wound angle, the SDK alias and three charged
ensembles. Twenty-four additional point/sphere/body ensembles include
Langevin. Pair and angle NVE drift ratios approach four under timestep
halving. Sixteen 100-digit shifted-core checks have maximum relative error
`6.67e-16`.

Five numerical audit records retain unchanged source decks for fractional
and mixed zero repulsive scales, additional wound nonbonded images and
the reciprocal cutoff convention. Source ignores the per-type scale in
its force loop; native honors it. At a long pair cutoff the wound source
system includes an extra nonbonded image, independently reconstructed to
`8.9e-16`. The mixed-scale energy bias is reconstructed to `3.3e-14`.
