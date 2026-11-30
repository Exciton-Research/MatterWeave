# GROMACS LJ/Coulomb switching validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gromacs --lmp /path/to/lmp --out /tmp/gromacs-results
```

[Results](results.json) retain 60 matched cases, 636 source frames,
84 exact native continuations and two separate source-limit audits.
Raw data, decks, dumps, thermo and midpoint checkpoints are included.
No source energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 8.00e-15 |
| Force | 4.50e-14 |
| Potential energy | 1.07e-14 |
| Pressure tensor | 6.79e-17 |

Controls include standalone LJ and combined LJ/Coulomb laws, heterogeneous
typed coefficients, three mix rules, two dielectrics, zero/nonzero Coulomb
onset, different LJ/Coulomb intervals, separate molecular weight channels,
NVE/NVT/NPT, ignored source shifting and primitive images. Thirty-six
additional native point/sphere/body controls across four baths all continue
exactly. Three NVE refinement series have drift ratios `3.99979` to `4.00001`.

Sixty-five independent 120-digit controls include thin/zero-width intervals,
last-interior cutoff floats and extreme charge products. Maximum scaled
error is `9.81e-15`; maximum reported relative error is `9.01e-14`. Tests
check Cartesian forces, all nine cell deformations, mixing/imports/overrides,
inactive limits, NumPy scalars, both JSON forms and continuation after
original source files are deleted.

The zero-width audit retains source NaN energy and finite force. Native
energy `-.251118440578` and force `-.785474715618` agree with independent
calculus within `8.89e-16` relatively. The Coulomb cutoff-tail audit retains
source energy/force `2.60209e-18` and `2.04085e-18`; native analytic tails
are `-1.42848e-49` and `-9.64996e-34`, with relative oracle error
`2.09e-14`. Nonfinite values are strings in JSON and unchanged in raw dumps.

See [equations, imports and source differences](../../../docs/gromacs.md).
