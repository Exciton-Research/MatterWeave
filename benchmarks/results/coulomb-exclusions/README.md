# Standalone Coulomb exclusion validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.coulomb_exclusions --lmp /path/to/lmp --out /tmp/coul-exclude-results
```

[Results](results.json) retain 64 matched cases, 712 source frames,
78 exact native continuations and three separate source-limit audits.
Raw data, decks, dumps, thermo and midpoint checkpoints are included.
No source energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.89e-15 |
| Force | 6.67e-16 |
| Potential energy | 9.72e-17 |
| Pressure tensor | 1.77e-19 |

Matched cases keep molecular pairs inside the reference neighbor reach.
They cover three dielectrics, full/fractional/no correction, different LJ
weights, like/unlike charges and NVE/NVT/NPT. Twenty-four additional native
point/sphere/body controls cover four baths, both standalone and composed
with point Ewald, all with exact continuation. Two NVE refinement series
have energy-drift ratios `3.99995` to `4.00001`.

There are 122 independent 100-digit bare-pair controls including zero
weights/charges and extreme products; maximum relative error is `7.22e-14`.
Tests check Cartesian forces, all nine cell changes, translated self-image
work and equality to Ewald's built-in exclusions beyond its real cutoff,
as well as NumPy scalars and continued protocols without original input.

The source uses its finite neighbor list without retesting nominal cutoff.
With cutoff 3.5/skin .3, it includes r=3.65 but omits r=3.85. Native's
complete topology correction includes both; the r=3.85 native energy/force
are `.0103896103896` / `.00269860010120`. A tiny-pair audit retains source
NaN energy/force; native gives `9.99999999999978e-201` and 1. Nonfinite
values are strings in JSON and unchanged in raw dumps.

See [equations, composition and source reach](../../../docs/coulomb-exclusions.md).
