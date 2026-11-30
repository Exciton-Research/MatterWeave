# Beck, Pirani and Wang-Frenkel validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled in the reference build:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.special_radial --lmp /path/to/lmp --out /tmp/special-radial-results
```

[Results](results.json) retain 113 matched source controls, 473 source
frames, 162 exact native continuations and three separate source-limit
audits. Coordinate/coefficient data, input decks, raw dumps/thermo and
midpoint checkpoints are retained. Matched controls apply no energy,
force or pressure correction.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.33e-15 |
| Force | 5.41e-13 |
| Potential energy | 1.51e-14 |
| Pressure tensor | 4.72e-16 |

Profiles cover signed Beck strength/core, smooth Beck cores, Pirani's LJ
and ion-like forms, a crossing-exponent model away from its singular
point, Wang-Frenkel unequal powers and minima, cutoff approaches, energy
shifts, NVE/NVT/NPT and primitive self images. The three cutoff modes and
Pirani's regularized logarithmic/crossing limits have 132 additional native
point/sphere/body controls across four baths, all with exact continuation.
Eleven NVE refinement series have drift ratios `3.9996` to `4.0001`.

There are 119 independent 100-digit direct-equation/derivative controls.
Maximum scaled error is `1.56e-14`; maximum relative error in tiny
Wang-Frenkel cutoff tails is `4.05e-14`. Tests check all Cartesian forces,
all nine cell deformations, independent lattice sums, source imports,
NumPy parameter scalars and continuation after original files are deleted.
Source runs at unequal mu/nu minima verify that the correct exponent on
cutoff/sigma is 2*mu; the inspected manual's minimum formula prints 2*nu.

Separate audits retain source NaN values as strings in valid JSON and
unchanged raw dump fields. At Pirani's removable exponent crossing, native
energy `1.72710646669` and force `15.3502898665` agree with independent
calculus within `1.78e-15`; source energy/forces are NaN. The alpha-zero,
beta=gamma logarithmic limit agrees within `8.89e-16`. Source Beck gives
finite energy `-.903012225281` but NaN forces at a smooth overlap;
native gives the same energy and its defined zero force.

See [equations, inputs and explicit native/source differences](../../../docs/special-radial.md).
