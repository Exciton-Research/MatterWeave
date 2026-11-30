# Finite Slater charge-pair validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.slater_coulomb --lmp /path/to/lmp --out /tmp/slater-pair-results
```

[Results](results.json) retain 67 matched cases, 499 source frames,
72 exact native continuations and three separate source-limit audits.
Raw data, decks, dumps, thermo and midpoint checkpoints are included.
No source energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.45e-15 |
| Force | 2.85e-16 |
| Potential energy | 1.05e-16 |
| Pressure tensor | 1.05e-17 |

Matched controls include three decay lengths, two global dielectrics,
three cutoff mixing rules, fractional Coulomb weights, NVE/NVT/NPT,
ignored source energy shifting and primitive image cells. Thirty-six
additional native point/sphere/body controls across four baths and three
cutoff modes have exact continuation. Three NVE refinement series have
energy-drift ratios `3.99995` to `4.00003`.

Eighty-three independent 110-digit energy/derivative controls cover finite
overlap, tiny cores, point limits and extreme charge products; maximum
relative error is `1.91e-13`. Tests check Cartesian forces, all nine cell
changes, source imports/mixing, NumPy scalars, JSON forms and continued
protocols without original input files.

Source overlap returns NaN energy/force; native gives finite energy
`-.04` and zero force for charges .2 and -.2. At r=1e-9 source force is
zero, while native force `-5.33333332533e-11` agrees with independent
calculus within `2.67e-15` relatively. An underflowing source charge
product gives energy/force zero; native retains `-7.29329433527e-301`
and `-3.23323583817e-201`, matching independent calculus within
`1.16e-13`. Nonfinite values are strings in JSON and unchanged in raw dumps.

See [equations, imports and conventions](../../../docs/slater-coulomb.md).
